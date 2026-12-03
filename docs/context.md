# NMR 2D project context

NMR 2D studies how much can be recovered about individual resonances from a crowded two-dimensional nuclear magnetic resonance (NMR) spectrum. The broader problem is **peak decomposition**: several components with different positions, amplitudes, widths and line shapes contribute to the same measured intensity. The current research question is more specific: **given one processed 2D spectrum, how reliably can we recover the number of contributing resonances and the time-ordered path of each one as overlap increases?**

## The observation and the target

Consider two resonances that begin at the same frequency coordinates and diverge slightly late in acquisition. Early samples contain their combined signal. By the time the frequencies differ, decay may have weakened the evidence for two components. A visible shoulder could also arise from a different line shape or from noise. This pair is a useful test because recovering its center, counting its components and assigning the correct late position to each component are three different achievements.

The input is one spectrum from one acquisition. Its two axes are spectral coordinates. Time enters through the acquisition and processing that produced the spectrum. For known times $t_1,\ldots,t_T$, the target for peak $i$ is the sequence $[p_i(t_1),\ldots,p_i(t_T)]$, where $p_i(t_j)=(x_{ij},y_{ij})$. The number of peaks varies. The peak list can be permuted freely, but exchanging two peaks’ late positions changes both trajectories. A stationary peak has the same valid coordinate at every time. Amplitude can vary independently and can remain simulator ground truth.

## Why simulate the acquisition?

Synthetic data give us the component count and trajectories even when an expert looking at the final spectrum would have several plausible interpretations. The broader benchmark can start with sums of static parametric peaks, including Voigt profiles, under controlled overlap and non-Gaussian noise. Varying the line-shape family, including the generalized-Lorentzian alternative explored in the project, tests whether an apparent gain depends on one assumed profile. Static scenes also reveal how often a model invents motion to explain unfamiliar broadening.

For moving peaks, the forward model matters. The plan is to synthesize the free induction decay (FID) through the existing simulator, then apply the acquisition windows and Fourier processing that produce the detector input. Natural decay and apodization weight different parts of the acquisition unequally. The mapping from trajectory time to acquisition indices, the axis units and orientation, and the representation retained by the network still need verification against a working example. A time label in the simulator alone does not establish that its position can be inferred from the processed spectrum.

The first input comparison uses the standard spectrum and several aligned spectra formed by applying different windows to the **same raw acquisition and noise realization**. These channels provide alternative weightings of the available samples. A pair that diverges late tests whether those weightings help recover the weaker part of a path. Train/test splits should group all windows and noise replicates of each underlying scene together.

## Why a detection transformer?

A detection transformer can assign one prediction to each member of an unordered set. Here, each accepted prediction represents one whole trajectory. The first baseline adapts RF-DETR Keypoint by assigning one keypoint to each known time. A box enclosing the path with a small, nonzero margin supplies the detector’s box target even for a stationary peak. A second baseline keeps the detector’s box machinery and predicts a reference position plus time-indexed offsets. Together these establish how far an existing detector can go before changing its proposal mechanism.

The architectural hypothesis concerns **local multiplicity**. A spectrum may contain far fewer peaks than the decoder’s total query budget, yet several peaks may occupy the region represented by one encoder token. That token might carry evidence for two similar peaks and a weaker third. Can it initialize three useful hypotheses, each with a position and a feature vector reflecting local peak properties? Neighboring tokens can also propose peaks in this region, so the first measurement is how many distinct true peaks already receive usable proposals before decoding.

Candidate experiments compare several parallel projections of a token with a small recurrent generator, such as a GRU or Mamba. Each emission proposes another **peak**. The trajectory times are coordinates within each emitted peak’s prediction. Holding the decoder, total query budget and emissions per token fixed makes the parallel and recurrent designs comparable. A separate comparison holds initial coordinates fixed and varies the content vector between a learned embedding, a projection of the selected token, and their sum. Box-free anchors and per-time reference points are further options if the baselines expose a localization limit.

## What would count as progress?

The main outcome is the **fraction of crowded clusters in which every true trajectory is recovered by a distinct prediction**, at a fixed false-positive rate per spectrum. Match predictions to targets once over the whole trajectory, with tolerances specified for each spectral axis. Independent matching at every time could give a perfect score to two predictions that switch identities. Report errors where paths diverge and the apparent displacement of stationary peaks alongside the cluster score.

| Comparison | What it tells us |
|---|---|
| Reduce pair separation in linewidth units at fixed total count. Separately increase count at fixed spectrum size. | Locates the transition from reliable recovery to missed or merged peaks and distinguishes local overlap from global load. |
| Move the same cluster across a patch boundary. Compare ordinary proposals with one ground-truth reference anchor per peak, withholding the later offsets. | Tests sensitivity to the proposal grid and whether the decoder can recover motion when given adequate starting positions. |
| Insert a weak third peak beside a strong pair, then repeat with the third peak absent. | Measures whether improved sensitivity comes at the cost of splitting the pair spuriously. |
| Compare two exactly coincident components with one component of summed amplitude, using identical paths, phases, line shapes and decay. | In an additive acquisition these produce the same noiseless signal. Component count is unidentifiable in this control. |

The first milestone is a reproducible spectrum-and-label example for a stationary peak, a nearly coincident curved pair and a pair that diverges late. The next is to train the RF-DETR baselines on crowded scenes and locate their recovery transition on held-out examples. A more complex head earns its place by improving recovery near that transition on fresh scenes, including paths from a different smooth family. If the baseline covers the physically relevant range, retaining it is a successful outcome.

## Related work

| Work | Connection to NMR 2D |
|---|---|
| Li et al., **DEEP Picker** (2021) | Trains on synthetic peaks of known composition and combines row and column predictions to deconvolve crowded 2D NMR spectra. It provides a domain-specific reference for the stationary limit. The additional target here is each peak’s ordered motion. [Paper](https://doi.org/10.1038/s41467-021-25496-5) |
| Ravel et al., **A general algorithm for peak-tracking in multi-dimensional NMR experiments** (2007) | Links peaks across a series of measured spectra. In that setting, consecutive experiments supply observations at successive conditions. Here the available temporal evidence comes from one acquisition. [Paper](https://doi.org/10.1007/s10858-006-9136-4) |
| Carion et al., **DETR** (2020), and Zhang et al., **DINO** (2022 preprint) | DETR supplies one-to-one set matching. DINO studies query initialization using encoder-selected anchors. These motivate matching whole paths and testing the contributions of a query’s starting position and content separately. [DETR](https://arxiv.org/abs/2005.12872) · [DINO](https://arxiv.org/abs/2203.03605) |
| Robinson et al., **RF-DETR** (2025 preprint), and the RF-DETR Keypoint implementation | Provides the baseline detector. Its custom keypoint output gives a concrete way to represent one ordered coordinate pair per time and one confidence score per peak. [Paper](https://arxiv.org/abs/2511.09554) · [Keypoint documentation](https://rfdetr.roboflow.com/latest/learn/run/keypoints/) |
| Stewart et al., **End-to-End People Detection in Crowded Scenes** (2016), and Chu et al., **One Proposal, Multiple Predictions** (2020) | Stewart et al. use a recurrent decoder to emit detections in crowded regions. Chu et al. predict several instances from one proposal using parallel branches. Together they motivate a direct comparison of recurrent and parallel peak proposals. [Stewart et al.](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Stewart_End-To-End_People_Detection_CVPR_2016_paper.html) · [Chu et al.](https://openaccess.thecvf.com/content_CVPR_2020/papers/Chu_Detection_in_Crowded_Scenes_One_Proposal_Multiple_Predictions_CVPR_2020_paper.pdf) |
| Gu and Dao, **Mamba** (2023 preprint) | Introduces an input-dependent state-space sequence model. Using its state to enumerate a short sequence of candidate peaks from a spectral token is a project hypothesis. Its value over a linear projection or GRU remains an empirical question. [Paper](https://arxiv.org/abs/2312.00752) |

The [peak trajectory handoff](https://chatgpt.com/library?file_id=libfile_17652356aa8c8191b8de3d3af06b3f3f&account_id=01963987-dd34-46eb-b8d2-f64d4a4e762e) contains the proposed curve family, fixture definitions, detector variants and implementation order.
