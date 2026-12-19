"""Post-training keypoint plots using the training processing and crop geometry."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import warnings

from hydra.utils import instantiate
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
import torch

from .experimental_analysis import read_peak_lists
from .partial_peak_metrics import listed_peak_metrics


ROOT = Path(__file__).resolve().parents[1]


def plain_config(config):
    return OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else config


def generator_config_for_loader(loader_config, dataset):
    """Recover original processing even when training used cached tuples."""
    metadata = getattr(dataset, 'metadata', {})
    return plain_config(metadata.get('config', loader_config.dataset))


def time_indices(fractions, requested):
    indices = []
    for fraction in requested:
        matches = np.flatnonzero(np.isclose(fractions, fraction, rtol=0, atol=1e-8))
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one target at fraction {fraction}; got {fractions}')
        indices.append(int(matches[0]))
    return indices


def ppm_to_crop_pixels(ppm, header, full_shape, origin):
    """Same decreasing, centered frequency axes used by AcquisitionGrid."""
    sw = np.array([header['FDF1SW'], header['FDF2SW']])
    obs = np.array([header['FDF1OBS'], header['FDF2OBS']])
    carrier = np.array([header['FDF1CAR'], header['FDF2CAR']])
    hz = (np.asarray(ppm) - carrier) * obs
    return (0.5 - hz / sw) * np.asarray(full_shape) - np.asarray(origin)


def visible_points(points, shape):
    points = np.asarray(points)
    return np.isfinite(points).all(-1) & (points >= 0).all(-1) & (points < np.asarray(shape)).all(-1)


@dataclass
class ExperimentalInferenceSample:
    name: str
    image: torch.Tensor
    full_spectrum: np.ndarray
    gt_positions: np.ndarray
    assignments: list[str]
    time_fractions: list[float]
    metadata: dict


def read_endpoint_table(data_root, source):
    """Read an optional endpoint list; coordinate deduplication is explicit.

    Repeated positions can be real distinct moving objects, so deduplication
    must be requested for a known duplicated export, not applied globally.
    """
    if source is None:
        return pd.DataFrame(columns=['Assignment', 'w1', 'w2']), dict(path=None, source_rows=0,
            retained_rows=0, removed_duplicate_assignments=[])
    options = dict(path=source) if isinstance(source, str) else source
    table = read_peak_lists(data_root, {'endpoint': options['path']})['endpoint'][['Assignment', 'w1', 'w2']].copy()
    table['Assignment'] = table.Assignment.astype(str)
    duplicates = table.duplicated(['w1', 'w2'])
    remove = duplicates if options.get('drop_duplicate_positions', False) else np.zeros(len(table), dtype=bool)
    audit = dict(path=str(Path(data_root)/options['path']), source_rows=len(table),
        retained_rows=int((~remove).sum()), repeated_position_rows=int(duplicates.sum()),
        removed_duplicate_assignments=table.Assignment[remove].tolist())
    return table[~remove], audit


def prepare_ft1_input(header, data, expected_shape):
    """Decode an NMRPipe FT1 into (direct frequency, complex indirect time).

    Accept either real interleaved States rows before TP or complex indirect
    time after TP. A denser direct frequency grid may be subsampled by an
    integer factor, preserving the full spectral width and carrier.
    """
    from . import nmr_numpy

    if (data.ndim != 2 or header.get('FDF1FTFLAG') != 0
            or header.get('FDF2FTFLAG') != 1 or header.get('FDF2QUADFLAG') != 1
            or header.get('FDF1QUADFLAG') != 0):
        raise ValueError('FT1 requires frequency-domain real F2 and time-domain States F1')
    order = list(header.get('FDDIMORDER', []))[:2]
    if order == [2, 1] and not np.iscomplexobj(data) and data.shape[0] % 2 == 0:
        data = nmr_numpy.real_to_complex(data.T)
    elif order != [1, 2] or not np.iscomplexobj(data):
        raise ValueError('Unsupported FT1 layout; expected real States rows or transposed complex F1')
    direct_size, n1 = data.shape
    if n1 > expected_shape[0]:
        raise ValueError('FT1 indirect acquisition exceeds training output size; no implicit truncation')
    target_direct = expected_shape[1]
    if direct_size < target_direct or direct_size % target_direct:
        raise ValueError('FT1 direct size must equal or be an integer multiple of training output size')
    ft_size = header.get('FDF2FTSIZE', direct_size)
    if ft_size != direct_size or header.get('FDF2X1', 0) or header.get('FDF2XN', 0):
        raise ValueError('FT1 must retain the full direct spectral width; extracted spectra are unsupported')
    if header.get('FDF2TDSIZE', target_direct) > target_direct:
        raise ValueError('FT1 direct acquisition exceeds training output size; no implicit time truncation')
    stride = direct_size // target_direct
    # Align fftshift's zero-frequency bin, also for odd output sizes.
    offset = direct_size // 2 - stride * (target_direct // 2)
    return data[offset::stride], dict(
        direct_frequency_stride=int(stride), direct_frequency_offset=int(offset),
        direct_input_size=int(direct_size),
        indirect_complex_points=int(n1),
        direct_phase_from_header=dict(p0=header.get('FDF2P0'), p1=header.get('FDF2P1')),
        completed_processing='indirect apodization, zero filling, Fourier transform and phase',
    )


def prepare_experimental_sample(generator_config, entry, data_root):
    """Read States FID or FT1, finish full-field processing, then take the training crop.

    Endpoint lists are outer-joined by assignment. Missing or out-of-crop
    endpoints are NaN; a visible start is kept even if its end is unavailable.
    No intermediate experimental coordinates are inferred from these lists.
    """
    import nmrglue as ng

    config, entry = plain_config(generator_config), plain_config(entry)
    full = config['full_generator']
    simulator = full['simulator']
    grid = simulator['grid']
    path = Path(data_root) / entry['fid']
    header, fid = ng.pipe.read(str(path))
    input_stage = entry.get('input_stage', 'fid')
    if input_stage not in ('fid', 'ft1'):
        raise ValueError('input_stage must be fid or ft1')
    sw = [header['FDF1SW'], header['FDF2SW']]
    training_sw = [grid['sw1'], grid['sw2']]
    widths_match = bool(np.allclose(sw, training_sw, rtol=1e-6))
    if not widths_match:
        message = (f'{path}: spectral widths differ from training: '
                   f'training [F1, F2] = {training_sw} Hz; inference [F1, F2] = {sw} Hz.')
        if not entry.get('allow_native_spectral_widths', False):
            raise ValueError(f'{message} Set allow_native_spectral_widths: true to use '
                             'the native inference grid without resampling.')
        warnings.warn(f'{message} Continuing with native inference spectral widths because '
                      'allow_native_spectral_widths: true; no resampling is applied.',
                      UserWarning, stacklevel=2)
    processor = instantiate(OmegaConf.create(simulator['processor']))
    processor.eval()
    if processor.return_complex:
        raise ValueError('Visualization requires real processed spectra')
    expected_shape = processor.output_shape(instantiate(OmegaConf.create(grid)))
    phase = entry.get('phase', {})
    if set(phase) - {'p0', 'p1', 'p0_indirect', 'p1_indirect'}:
        raise ValueError('phase supports p0, p1, p0_indirect, p1_indirect')
    processing_metadata = {}
    if input_stage == 'fid':
        if fid.ndim != 2 or fid.shape[0] % 2 or not np.iscomplexobj(fid):
            raise ValueError(f'{path}: expected complex direct FID with interleaved States rows')
        if header.get('FDF1FTFLAG', 0) or header.get('FDF2FTFLAG', 0):
            raise ValueError(f'{path}: input is already Fourier transformed; use input_stage: ft1 for FT1')
        if fid.shape[0] // 2 > expected_shape[0] or fid.shape[1] > expected_shape[1]:
            raise ValueError(f'{path}: acquisition exceeds training output size; no implicit truncation')
        n_scans = fid.shape[0]
        spectrum = np.asarray(processor(fid[0::2], fid[1::2], p0_sigma=0.0, **phase))
    else:
        if {'p0', 'p1'} & set(phase):
            raise ValueError('FT1 direct phase is already applied; phase only accepts p0_indirect and p1_indirect')
        ft1, processing_metadata = prepare_ft1_input(header, fid, expected_shape)
        n_scans = 2 * ft1.shape[1]
        spectrum = np.asarray(processor.process_ft1(ft1, **phase))
    if spectrum.shape != expected_shape or not np.isfinite(spectrum).all():
        raise ValueError(f'{path}: invalid processed shape/values: {spectrum.shape}')
    normalization = full.get('data_normalization_value')
    maximum = np.abs(spectrum).max()
    if normalization is not None and maximum > 0:
        spectrum = spectrum * (normalization / maximum)
    shape, origin = np.array(config['crop_shape']), np.array(config['crop_origin_px'])
    if np.any(shape <= 0) or np.any(origin < 0) or np.any(origin + shape > expected_shape):
        raise ValueError('Crop must lie inside the processed spectrum')
    row, col = origin
    height, width = shape
    image = torch.from_numpy(np.asarray(spectrum[row:row+height, col:col+width], dtype=np.float32).copy())[None]
    tables, list_audit = {}, {}
    for endpoint in ('start', 'end'):
        tables[endpoint], list_audit[endpoint] = read_endpoint_table(data_root, entry.get(f'{endpoint}_peak_list'))
    joined = tables['start'][['Assignment', 'w1', 'w2']].merge(
        tables['end'][['Assignment', 'w1', 'w2']], on='Assignment', how='outer',
        suffixes=('_start', '_end'), validate='one_to_one')
    ppm = np.stack([joined[['w1_start', 'w2_start']].to_numpy(dtype=float),
                    joined[['w1_end', 'w2_end']].to_numpy(dtype=float)], axis=1)
    pixels = ppm_to_crop_pixels(ppm, header, expected_shape, origin)
    present = np.isfinite(pixels).all(-1)
    visible = visible_points(pixels, shape)
    pixels[~visible] = np.nan
    keep = visible.any(-1)
    fractions = list(entry.get('time_fractions', [0.0, 1.0]))
    if len(fractions) != 2:
        raise ValueError('Experimental endpoint lists require exactly two time fractions')
    metadata = dict(fid=str(path), fid_shape=list(fid.shape), full_shape=list(expected_shape),
        input_stage=input_stage, input_processing=processing_metadata,
        crop_shape=shape.tolist(), crop_origin_px=origin.tolist(), processor=simulator['processor'],
        processor_training=processor.training,
        processor_normalization_enabled=processor.normalize,
        phase=phase, data_normalization_value=normalization,
        normalization_order=('full spectrum before crop; no crop renormalization'
            if processor.normalize or normalization is not None else
            'no dataset normalization; crop supplied to model without scaling'),
        peak_lists={key: list_audit[key]['path'] for key in ('start', 'end')}, peak_list_audit=list_audit,
        source_endpoint_counts=present.sum(0).tolist(), visible_endpoint_counts=visible.sum(0).tolist(),
        outside_crop_endpoint_counts=(present & ~visible).sum(0).tolist(),
        missing_endpoint_counts=(~present).sum(0).tolist(),
        observed_mhz=[header['FDF1OBS'], header['FDF2OBS']],
        carrier_ppm=[header['FDF1CAR'], header['FDF2CAR']], spectral_widths_hz=sw,
        spectral_widths_match_training=widths_match,
        hz_per_pixel=(np.asarray(sw)/expected_shape).tolist(),
        ppm_per_pixel=(np.asarray(sw)/expected_shape/[header['FDF1OBS'], header['FDF2OBS']]).tolist(),
        protein=entry.get('protein'), measurement_kind=entry.get('measurement_kind'),
        annotation_kind=entry.get('annotation_kind', 'endpoint_lists'),
        measured_last_scan_time_s=(n_scans-1)*grid['t_r'],
        training_last_scan_time_s=(2*grid['n1']-1)*grid['t_r'],
        endpoint_note=entry.get('endpoint_note', 'Coordinates supplied by endpoint peak lists'))
    title_path = path.parent/'pdata/1/title'
    metadata['acquisition_title'] = title_path.read_text(errors='replace').strip() if title_path.exists() else None
    if (path.parent/'acqus').exists():
        acquisition = ng.bruker.read_acqus_file(str(path.parent))['acqus']
        metadata['acquisition_parameters'] = dict(NS=acquisition.get('NS'), DS=acquisition.get('DS'),
            D1_s=acquisition.get('D', [None, None])[1], TE_K=acquisition.get('TE'))
    metadata['process_spacing_note'] = 'Durations use training t_r; actual scan timestamps are not provided.'
    return ExperimentalInferenceSample(entry['name'], image, spectrum, pixels[keep],
        joined.Assignment[keep].astype(str).tolist(), fractions, metadata)


def _assignment_time_indices(fractions, match_all_keypoints=False):
    if not match_all_keypoints and all(np.isclose(fractions, t).any() for t in (0., 1.)):
        return time_indices(fractions, [0., 1.])
    return list(range(len(fractions)))


SPECTRUM_CONTOUR_LEVELS = (0.02, 0.05, 0.1, 0.2, 0.5)


def plot_spectrum_contours(ax, image, *, levels=SPECTRUM_CONTOUR_LEVELS):
    """Draw the contours used for normalized spectra in the inference plots."""
    return ax.contour(image, levels=levels, colors='0.5', linewidths=0.5)


def plot_keypoints(image, gt, predicted, fractions, title, *, display_power=0.5, levels=SPECTRUM_CONTOUR_LEVELS, plot_background=False, plot_contours=True,
                   matched_pairs=None, assignment_threshold_px=4.0, assignment_distance_mode='rms',
                   match_all_keypoints=False):
    """GT, predictions, and overlay; rows=f1, columns=f2, no transposition.

    Lines only connect sampled locations; they are not measured trajectories.
    The display power transform is applied only to the plotted background.
    Colors identify matched/unmatched GT and predictions using the shift gate.
    GT without the required labels is displayed as unmatched.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    image = np.asarray(image).squeeze()
    if image.ndim != 2 or display_power <= 0:
        raise ValueError('Expected a 2D spectrum and positive display power')
    gt, predicted = np.asarray(gt), np.asarray(predicted)
    if matched_pairs is None:
        indices = _assignment_time_indices(fractions, match_all_keypoints)
        matched_pairs = listed_peak_metrics(gt[:, indices], predicted[:, indices],
            assignment_threshold_px, distance_mode=assignment_distance_mode)['pairs']
    pairs = np.asarray(matched_pairs, dtype=int).reshape(-1, 2)
    gt_matched = np.isin(np.arange(len(gt)), pairs[:, 0])
    pred_matched = np.isin(np.arange(len(predicted)), pairs[:, 1])
    background = np.sign(image) * np.abs(image)**display_power
    vmax = np.quantile(np.abs(background), .995)
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X']
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.5), sharex=True, sharey=True)
    gt_groups = (('GT matched', gt[gt_matched], 'lime', '-'),
                 ('GT unmatched', gt[~gt_matched], 'black', '-'))
    pred_groups = (('Prediction matched', predicted[pred_matched], '#b44cff', '--'),
                   ('Prediction unmatched', predicted[~pred_matched], '#d62728', '--'))
    groups = [gt_groups, pred_groups, gt_groups + pred_groups]
    for ax, entries, label in zip(axes, groups, ['GT keypoints', 'Predicted keypoints', 'Overlay']):
        if plot_background:
            ax.imshow(background, cmap='gray', origin='lower', vmin=-vmax, vmax=vmax)
        if plot_contours:
            plot_spectrum_contours(ax, image, levels=levels)
        for group_label, points, color, style in entries:
            for trajectory in points:
                ax.plot(trajectory[:, 1], trajectory[:, 0], style, color=color, lw=.7, alpha=.7)
            for i in range(len(fractions)):
                ax.scatter(points[:, i, 1], points[:, i, 0], s=24, marker=markers[i % len(markers)],
                           facecolors='none', edgecolors=color, linewidths=.8,
                           label=group_label if i == 0 else '_nolegend_')
        ax.set_title(label)
        ax.set_xlabel('f2 / crop column (pixels)')
        ax.set_xlim(-.5, image.shape[1]-.5)
        ax.set_ylim(-.5, image.shape[0]-.5)
    axes[0].set_ylabel('f1 / crop row (pixels)')
    handles = [Line2D([], [], color=color, ls=style, label=label)
               for label, _, color, style in gt_groups + pred_groups]
    handles += [Line2D([], [], color='black', marker=markers[i % len(markers)], ls='',
                       markerfacecolor='none', label=f't/T = {fraction:g}') for i, fraction in enumerate(fractions)]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .02), ncol=4)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, .19, 1, .94))
    return fig


@torch.inference_mode()
def predict_sample(model, image, k, threshold, *, return_display_image=False):
    """Infer once, optionally returning the normalized crop used for plotting.

    YoloDetectionModel owns the normalization policy. Models without that API
    keep the existing dataset-normalized input. Display images remain on the
    original grid, before upscaling and feature preprocessing. Module modes and
    the supplied image are preserved, including on failure.
    """
    image = torch.as_tensor(image, dtype=torch.float32)
    if image.ndim == 2:
        image = image[None]
    modes = {module: module.training for module in model.modules()}
    try:
        model.eval()
        # A normalizer may work in place; fixed callback samples must stay raw.
        batch = image[None].to(next(model.parameters()).device).clone()
        if callable(getattr(model, 'normalize_input', None)):
            normalized = model.normalize_input(batch)
            display_image = normalized[0].detach().cpu().clone()
            output = model(normalized, normalize=False)
        else:
            display_image = batch[0].detach().cpu().clone()
            output = model(batch)
        predicted, _ = model.extract_predictions(output, image.shape[-2:], peak_threshold=threshold)[0]
        if np.asarray(predicted).ndim != 2 or predicted.shape[1] != 2*k:
            raise ValueError('Detector localization dimension must match target_time_fractions')
        predicted = np.asarray(predicted).reshape(-1, k, 2)
        return (predicted, display_image) if return_display_image else predicted
    finally:
        for module, mode in modes.items():
            module.training = mode


def match_shift_predictions(gt, predicted, fractions, *, threshold_px=4.0, distance_mode='rms',
                            match_all_keypoints=False):
    """Assign absolute start/end positions before comparing end-minus-start shifts.

    Both endpoint labels are required. Unmatched counts refer to complete GT
    pairs; single-ended labels are reported separately. Extra predictions are
    unassigned candidates, not negative labels on partially annotated data.
    """
    indices = time_indices(fractions, [0., 1.])
    gt, predicted = np.asarray(gt), np.asarray(predicted)
    assignment_indices = list(range(len(fractions))) if match_all_keypoints else indices
    metrics = listed_peak_metrics(gt[:, assignment_indices], predicted[:, assignment_indices], threshold_px,
                                  distance_mode=distance_mode)
    pairs = np.asarray(metrics['pairs'], dtype=int).reshape(-1, 2)
    gt_shifts = gt[pairs[:, 0], indices[1]]-gt[pairs[:, 0], indices[0]]
    predicted_shifts = predicted[pairs[:, 1], indices[1]]-predicted[pairs[:, 1], indices[0]]
    # The assigned GT may not be the nearest after one-to-one assignment.
    # Exclude its original row ID explicitly rather than taking sorted index 1.
    eligible = np.flatnonzero(np.isfinite(gt[:, assignment_indices]).all(axis=(1, 2)))
    squared = np.square(predicted[pairs[:, 1]][:, None, assignment_indices]
                        - gt[None, eligible][:, :, assignment_indices]).sum(-1)
    distances = np.sqrt(squared.mean(-1) if distance_mode == 'rms' else squared.max(-1))
    distances[pairs[:, 0, None] == eligible[None]] = np.inf
    other_distances = distances.min(axis=1) if len(eligible) else np.full(len(pairs), np.inf)
    return dict(pairs=pairs,
        gt_shifts_px=gt_shifts, predicted_shifts_px=predicted_shifts,
        shift_mae_px=np.abs(predicted_shifts-gt_shifts).mean(0).tolist() if len(pairs) else [None, None],
        second_closest_gt_distance_px=[float(d) if np.isfinite(d) else None for d in other_distances],
        n_matched=len(pairs), n_unmatched_gt=metrics['n_missed'],
        n_unmatched_predictions=len(metrics['unmatched_prediction_indices']),
        n_gt_without_endpoints=metrics['n_missing_labels'],
        unmatched_gt_indices=metrics['missed_gt_indices'],
        unmatched_prediction_indices=metrics['unmatched_prediction_indices'],
        assignment_threshold_px=float(threshold_px), assignment_distance_mode=distance_mode,
        assignment_time_fractions=np.asarray(fractions)[assignment_indices].tolist())


def plot_shift_scatter(matched, title, *, units='pixels', hz_per_pixel=None,
                       axis_labels=('15N', '1H'), color_crowding=False):
    """GT vs predicted shifts, per-axis MAE and shared log crowding colors.

    Crowding is distance to the nearest GT other than the assigned object,
    measured in pixels with the assignment's keypoints and distance mode.
    Colors use a fixed logarithmic scale from 0.5 to 15 pixels, clipping
    distances at those limits. No colorbar is shown. Gray points have no
    other complete GT available.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    if len(axis_labels) != 2:
        raise ValueError('axis_labels must identify the row/f1 and column/f2 dimensions')
    if units == 'pixels':
        scale, unit_label = np.ones(2), 'pixels'
    elif units == 'hz':
        steps = np.asarray(hz_per_pixel, dtype=float)
        if steps.shape != (2,) or not np.isfinite(steps).all() or np.any(steps <= 0):
            raise ValueError('Hz plots require positive finite hz_per_pixel for both axes')
        # Both spectrum axes decrease with frequency: positive Hz is negative pixels.
        scale, unit_label = -steps, 'Hz'
    else:
        raise ValueError('Shift plot units must be pixels or hz')
    truth = matched['gt_shifts_px']*scale
    predicted = matched['predicted_shifts_px']*scale
    distances = np.asarray(matched['second_closest_gt_distance_px'], dtype=float)
    clipped_distances = np.clip(distances, .5, 15.)
    finite = np.isfinite(distances)
    color_norm = LogNorm(vmin=.5, vmax=15., clip=True)
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('0.6')
    names = {'15N': r'$^{15}N$', '1H': r'$^{1}H$'}
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5), layout='constrained')
    for dimension, ax in enumerate(axes):
        label = names.get(axis_labels[dimension], axis_labels[dimension])
        if color_crowding:
            color_options = dict(c=np.ma.masked_invalid(clipped_distances), cmap=cmap,
                                 norm=color_norm, plotnonfinite=True) if finite.any() else dict(color='0.6')
        else:
            color_options = dict(color='C1')
        ax.scatter(truth[:, dimension], predicted[:, dimension], s=24, alpha=.8, **color_options)
        values = np.concatenate([truth[:, dimension], predicted[:, dimension], [0.]])
        low, high = float(values.min()), float(values.max())
        padding = .08*(high-low) if high > low else 1.
        limits = (low-padding, high+padding)
        ax.plot(limits, limits, '--', color='gray', linewidth=1, label='y = x')
        ax.axhline(0, color='gray', linewidth=.5, alpha=.4)
        ax.axvline(0, color='gray', linewidth=.5, alpha=.4)
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel(f'GT {label} shift ({unit_label})')
        ax.set_ylabel(f'Predicted {label} shift ({unit_label})')
        mae = float(np.abs(predicted[:, dimension]-truth[:, dimension]).mean()) if len(truth) else None
        mae_label = f'{mae:.3g} {unit_label}' if mae is not None else 'N/A'
        ax.set_title(f'{label} | MAE: {mae_label}')
        ax.grid(alpha=.2)
        if (~finite).any():
            ax.add_artist(ax.legend(handles=[Line2D([], [], marker='o', color='0.6', ls='',
                label='No other complete GT')], loc='lower right'))
        ax.legend(loc='best')
        if not matched['n_matched']:
            ax.text(.5, .55, 'No matched start/end pairs', transform=ax.transAxes, ha='center')
    mode = 'RMS' if matched['assignment_distance_mode'] == 'rms' else 'max per keypoint'
    assignment_label = 'keypoint' if len(matched.get('assignment_time_fractions', [0, 1])) > 2 else 'start/end'
    figure.suptitle(f"{title}\nMatched: {matched['n_matched']} | unmatched GT: {matched['n_unmatched_gt']} | "
                   f"unmatched predictions: {matched['n_unmatched_predictions']}\n{assignment_label} {mode} ≤ "
                   f"{matched['assignment_threshold_px']:g} px | "
                   f"GT without required labels: {matched['n_gt_without_endpoints']}")
    return figure


@dataclass
class PreparedInferenceSample:
    """A fixed processed image and labels, reusable across epochs and confidences."""
    name: str
    image: torch.Tensor
    gt: np.ndarray
    time_fractions: list[float]
    metadata: dict
    hz_per_pixel: list[float] | None = None


def synthetic_frequency_steps(config):
    config = plain_config(config)
    if 'full_generator' not in config:
        return None
    simulator = config['full_generator']['simulator']
    grid = instantiate(OmegaConf.create(simulator['grid']))
    shape = instantiate(OmegaConf.create(simulator['processor'])).output_shape(grid)
    return (np.array([grid.sw1, grid.sw2])/shape).tolist()


def prepare_inference_samples(dataset, generator_config, settings):
    """Freeze selected validation examples and experimental processing once."""
    config, settings = plain_config(generator_config), plain_config(settings)
    fractions = list(config['target_time_fractions'])
    samples = []
    steps = synthetic_frequency_steps(config) if settings.get('synthetic_indices', [0, 1, 2]) else None
    for index in settings.get('synthetic_indices', [0, 1, 2]):
        if not 0 <= index < len(dataset):
            raise IndexError(f'Synthetic visualization index {index} outside dataset of size {len(dataset)}')
        image, positions, _, _ = dataset[index]
        if positions.ndim != 2 or positions.shape[1] != 2*len(fractions):
            raise ValueError('Synthetic dataset must use localization_only=True and matching target fractions')
        samples.append(PreparedInferenceSample(f'synthetic/sample_{index:04d}',
            torch.as_tensor(image).detach().cpu().clone(), np.asarray(positions).reshape(-1, len(fractions), 2).copy(),
            fractions, dict(dataset_index=index), steps))
    experimental_path = settings.get('experimental_config')
    if experimental_path:
        experimental = plain_config(OmegaConf.load(ROOT/experimental_path))
        for entry in experimental['samples']:
            if Path(entry['name']).name != entry['name']:
                raise ValueError('Experimental sample name must be a filename without directories')
            time_indices(fractions, entry.get('time_fractions', [0, 1]))
            sample = prepare_experimental_sample(config, entry, experimental['data_root'])
            samples.append(PreparedInferenceSample(f'experimental/{sample.name}', sample.image,
                sample.gt_positions, sample.time_fractions, dict(assignments=sample.assignments, **sample.metadata),
                sample.metadata['hz_per_pixel']))
    return samples


def peak_data_table(gt, predicted, pairs, *, time_fractions, gt_time_fractions, metadata):
    """One row per GT, then unmatched predictions; keypoint suffixes are model indices.

    Experimental coordinates use native ppm geometry. Without a calibrated ppm
    reference (synthetic data), columns explicitly contain crop pixels instead.
    Missing GT keypoints and unmatched coordinates remain empty CSV cells.
    """
    gt = np.asarray(gt)
    predicted = np.asarray(predicted)
    indices = time_indices(time_fractions, gt_time_fractions)
    expanded_gt = np.full((len(gt), len(time_fractions), 2), np.nan)
    expanded_gt[:, indices] = gt
    geometry_keys = ('full_shape', 'crop_origin_px', 'spectral_widths_hz', 'observed_mhz', 'carrier_ppm')
    unit = 'px'
    if all(key in metadata for key in geometry_keys):
        # Local import avoids the reference-inference module's import cycle.
        from .reference_inference import crop_pixels_to_ppm
        expanded_gt = crop_pixels_to_ppm(expanded_gt, metadata)
        predicted = crop_pixels_to_ppm(predicted, metadata)
        unit = 'ppm'
    columns = ['peak_assignment'] + [
        f'{source}_{unit}{axis + 1}_{keypoint}'
        for source in ('gt', 'pred') for axis in range(2) for keypoint in range(len(time_fractions))]
    assignments = metadata.get('assignments', [''] * len(gt))
    if len(assignments) != len(gt):
        raise ValueError('Peak assignments must correspond to GT rows')
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    matches = dict(pairs.tolist())
    matched_predictions = set(pairs[:, 1])
    empty = np.full((len(time_fractions), 2), np.nan)
    rows = []
    for index, points in enumerate(expanded_gt):
        pred = predicted[matches[index]] if index in matches else empty
        rows.append([assignments[index], *points.T.ravel(), *pred.T.ravel()])
    for index, points in enumerate(predicted):
        if index not in matched_predictions:
            rows.append(['', *empty.T.ravel(), *points.T.ravel()])
    return pd.DataFrame(rows, columns=columns), unit


def save_inference_visualizations(model, dataset, generator_config, output_dir, settings,
                                  *, threshold, checkpoint=None, prepared_samples=None,
                                  save_peaks_data=False, save_data=False):
    """Export predictions/metrics, optional matched peak CSVs and independent plots.

    Enable CSVs with save_peaks_data=True or settings['save_peaks_data']=True.
    """
    import matplotlib.pyplot as plt
    from .inference_metrics import inference_metrics

    config, settings = plain_config(generator_config), plain_config(settings)
    fractions = list(config['target_time_fractions'])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = dict(checkpoint=str(checkpoint) if checkpoint else None, threshold=float(threshold),
                    target_time_fractions=fractions, generator_config=config, samples=[])
    if getattr(model, 'inference_normalization', None) is not None:
        manifest['normalization'] = plain_config(model.inference_normalization)
    shift = settings.get('shift_plot', {})
    shift_enabled = shift.get('enabled', True)
    scatter = settings.get('log_scatter_plots', shift_enabled) and shift_enabled
    keypoints = settings.get('log_keypoints_plots', True)
    save_peaks_data = save_peaks_data or settings.get('save_peaks_data', False)
    formats = settings.get('formats', ['png'])
    if any(extension not in ('png', 'pdf', 'svg') for extension in formats):
        raise ValueError('Supported visualization formats: png, pdf, svg')
    metric_options = dict(threshold_px=shift.get('assignment_threshold_px', 4.),
                          distance_mode=shift.get('assignment_distance_mode', 'rms'),
                          axis_labels=shift.get('axis_labels', ['15N', '1H']))
    samples = prepared_samples if prepared_samples is not None else prepare_inference_samples(dataset, config, settings)
    records_by_domain = {}

    def save_figure(figure, stem):
        try:
            for extension in formats:
                figure.savefig(Path(str(stem)+'.'+extension), dpi=180)
        finally:
            plt.close(figure)

    for sample in samples:
        indices = time_indices(fractions, sample.time_fractions)
        all_predicted, display_image = predict_sample(model, sample.image, len(fractions), threshold,
                                                     return_display_image=True)
        predicted = all_predicted[:, indices]
        gt, times = sample.gt, sample.time_fractions
        stem = output_dir/sample.name
        stem.parent.mkdir(parents=True, exist_ok=True)
        title = f'{sample.name} | GT: {len(gt)}, predictions: {len(predicted)} | confidence > {threshold:g}'
        shift_arrays, shift_metadata = {}, {}
        matched = None
        if shift_enabled:
            matched = match_shift_predictions(gt, predicted, times,
                threshold_px=metric_options['threshold_px'], distance_mode=metric_options['distance_mode'],
                match_all_keypoints=shift.get('match_all_keypoints', False))
            if scatter:
                save_figure(plot_shift_scatter(matched, title,
                    units=shift.get('units', 'pixels'), hz_per_pixel=sample.hz_per_pixel,
                    axis_labels=metric_options['axis_labels']), Path(str(stem)+'_shifts'))
            shift_arrays = dict(shift_matched_pairs=matched['pairs'], gt_shifts_px=matched['gt_shifts_px'],
                predicted_shifts_px=matched['predicted_shifts_px'],
                second_closest_gt_distance_px=np.asarray(matched['second_closest_gt_distance_px'], dtype=float))
            shift_metadata['shift_assignment'] = {key: value for key, value in matched.items()
                if key not in ('pairs', 'gt_shifts_px', 'predicted_shifts_px')}
            shift_metadata['shift_assignment'].update(pairs=matched['pairs'].tolist(), plot_units=shift.get('units', 'pixels'))
        if matched is not None:
            pairs = matched['pairs']
            assignment_times = matched['assignment_time_fractions']
        elif keypoints or save_peaks_data:
            # Peak colors and CSVs share the same assignment even when shift
            # export is off or the detector does not include both endpoints.
            match_indices = _assignment_time_indices(times, shift.get('match_all_keypoints', False))
            pairs = listed_peak_metrics(gt[:, match_indices], predicted[:, match_indices],
                metric_options['threshold_px'], distance_mode=metric_options['distance_mode'])['pairs']
            assignment_times = np.asarray(times)[match_indices].tolist()
        if keypoints:
            save_figure(plot_keypoints(display_image, gt, predicted, times, title,
                display_power=settings.get('display_power', .5), matched_pairs=pairs), stem)
        if save_peaks_data:
            table, unit = peak_data_table(gt, all_predicted, pairs, time_fractions=fractions,
                gt_time_fractions=times, metadata=sample.metadata)
            csv_path = Path(str(stem)+'_peaks.csv')
            table.to_csv(csv_path, index=False, na_rep='')
            shift_metadata['peaks_data'] = dict(path=str(csv_path.relative_to(output_dir)),
                units=unit, keypoint_time_fractions=fractions, n_rows=len(table),
                pairs=np.asarray(pairs, dtype=int).reshape(-1, 2).tolist(),
                assignment_threshold_px=float(metric_options['threshold_px']),
                assignment_distance_mode=metric_options['distance_mode'],
                assignment_time_fractions=assignment_times)
        domain = sample.name.split('/')[0]
        record = dict(gt=gt, predicted=predicted, time_fractions=times, hz_per_pixel=sample.hz_per_pixel)
        records_by_domain.setdefault(domain, []).append(record)
        metrics = inference_metrics([record], complete_annotations=domain == 'synthetic', **metric_options)
        if save_data:
            np.savez_compressed(Path(str(stem)+'.npz'), image=np.asarray(sample.image),
                display_image=np.asarray(display_image), gt=gt,
                predicted=predicted, predicted_all_times=all_predicted, time_fractions=times,
                model_time_fractions=fractions, **shift_arrays)
        manifest['samples'].append(dict(name=sample.name, n_gt=len(gt), n_predictions=len(predicted),
            time_fractions=times, metrics=metrics, **sample.metadata, **shift_metadata,
            display_image_stage=('after_model_normalization_before_upscaling'
                if callable(getattr(model, 'normalize_input', None)) else 'supplied_crop')))
    manifest['metrics'] = {domain: inference_metrics(records, complete_annotations=domain == 'synthetic',
        **metric_options) for domain, records in records_by_domain.items()}
    (output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    return manifest
