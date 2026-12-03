import numpy as np
import scipy

def sin_pod(x, off=0., end=0.98, pow=1.0, c=1.0):
    """
    Shifted sine-bell apodization

    Parameters
    ----------
    x : ndarray
        Array of NMR data.
    off : float
        Offset start of sine-bell as a percentage of the trace (0 -> 1).
    end : float
        End of of sine-bell as a percentage of the trace (0 -> 1).
    pow : float
        Power to raise sine-bell to.
    c : float
        First point scale value.
    """
    size = x.shape[-1]
    # apod = np.power(np.sin(np.pi * off + np.pi * (end - off) * np.arange(size) /
    #                 (size - 1)).astype(x.dtype), pow).astype(x.dtype)
    apod = np.power(
        np.sin(
            np.pi * np.linspace(off, end, size)
            ).astype(x.dtype),
        pow).astype(x.dtype)
    y = apod * x
    y[..., 0] = y[..., 0] * c
    return y

def inverse_sin_pod(x, off=0., end=0.98, pow=1.0, c=1.0):
    """
    Inverse shifted sine-bell apodization

    Parameters
    ----------
    x : ndarray
        Array of NMR data.
    off : float
        Offset start of sine-bell as a percentage of the trace (0 -> 1).
    end : float
        End of of sine-bell as a percentage of the trace (0 -> 1).
    pow : float
        Power to raise sine-bell to.
    c : float
        First point scale value.
    """
    size = x.shape[-1]
    apod = np.power(
        np.sin(
            np.pi * np.linspace(off, end, size)
            ).astype(x.dtype),
        pow).astype(x.dtype)
    y = x / apod
    y[..., 0] = y[..., 0] / c
    return y

def caclulate_zpad(x, zf=1):
    size = x.shape[-1]
    # set zpad, the number of zeros to be padded
    zpad = size * 2 ** zf - size

    # auto is applied on top of other parameters:
    fsize = size + zpad
    fsize = 2 ** (np.ceil(np.log(fsize) / np.log(2)))
    zpad = fsize - size

    if zpad < 0:
        zpad = 0
    return int(zpad)

def inv_fft(x, return_freq=False, d=None):
    """
    the same as `fft_positive` in `nmrglue/process/proc_base.py
    ```
    def fft_positive(data):
    # a positive exponential is the same as a IFFT, but we need to undo
    # the 1/N scaling
    s = float(data.shape[-1])
    return (np.fft.fftshift(np.fft.ifft(data, axis=-1).astype(data.dtype), -1)
            * s)
    ```
    """
    value = np.fft.fftshift(
        np.fft.ifft(x, axis=-1).astype(x.dtype),
        -1)* x.shape[-1]
    if return_freq:
        freq = np.fft.fftshift(
            np.fft.fftfreq(x.shape[-1], d=1.0 / x.shape[-1] if d is None else d), -1)
        return freq, value
    return value

def inverse_inv_fft(x):
    return np.fft.fft(np.fft.ifftshift(x / x.shape[-1], -1), axis=-1).astype(x.dtype)

def phase_shift(x, p0=0.0, p1=0.0):
    size = x.shape[-1]
    apod = np.exp(1.0j * (np.deg2rad(p0) + (np.deg2rad(p1) * np.arange(size) / size))
                  ).astype(x.dtype)
    return apod * x

def real_to_complex(x):
    return x.real[..., ::2] + 1j*x.real[..., 1::2]

# Solvent Filter from nmrglue\process\pipe_proc.py
def sol_general(data, filter, w=16, mode='same'):
    """
    Solvent filter with generic filter.

    Algorithm described in: Marion et al. JMR 1989 84 425-430

    Parameters
    ----------
    data : 1D or 2D ndarray
        Array of 1D or 2D NMR data.
    filter : ndarray
        Filter to convolve with data.  Not used in solvent filter functions
        which specific the filter, e.g. sol_boxcar.
    w : int, optional
        Filter length.  Not used here but is used in solent filter functions
        which specify the filter, e.g. sol_boxcar.
    mode : {'valid', 'same', 'full'}, optional
        Convolution mode, 'same' should be used.

    Returns
    -------
    ndata : 1D or 2D ndarray
        NMR data with solvent filter applied

    """
    A = filter.sum()
    if data.ndim == 2:
        filter = np.atleast_2d(filter)
    return data - scipy.signal.convolve(data, filter, mode=mode) / A

# from nmrglue\process\pipe_proc.py
def sol_boxcar(data, w=16, mode='same'):
    """
    Solvent filter with boxcar filter.  See :py:func:`sol_general`.
    """
    filter = scipy.signal.windows.boxcar(w) # changed from scipy.signal.boxcar to scipy.windows.signal.boxcar
    return sol_general(data, filter, w=w, mode=mode)

# from nmrglue\process\pipe_proc.py
def sol_sine(data, w=16, mode='same'):
    """
    Solvent filter with sine-bell filter. See :py:func:`sol_general`.
    """
    filter = np.cos(np.pi * np.linspace(-0.5, 0.5, w))
    return sol_general(data, filter, w=w, mode=mode)

# from nmrglue\process\pipe_proc.py
def sol_sine2(data, w=16, mode='same'):
    """
    Solvent filter with square sine-bell filter. See :py:func:`sol_general`.
    """
    filter = np.cos(np.pi * np.linspace(-0.5, 0.5, w)) ** 2
    return sol_general(data, filter, w=w, mode=mode)

def sol(data, mode="low", fl=16, fs=1, head=0):
    """
    Solvent filter

    Parameters
    ----------
    dic : dict
        Dictionary of NMRPipe parameters.
    data : ndarray
        Array of NMR data.
    mode : {'low'}
        Filter mode.  Currently only 'low' is implemented.
    fl : int
        Length of filter in points.
    fs : {1, 2, 3}
        Shape of lowpass filter 1 : boxcar, 2: sine 3 : sine squared.
    head :
        Number of points to skip when applying filter.

    Returns
    -------
    ndic : dict
        Dictionary of updated NMRPipe parameters.
    ndata : ndarray
        Array of NMR data with a solvent filter applied.

    Notes
    -----
    This different from NMRPipe's SOL function in the only the low pass filter
    has been implemented. In addition the `mir`, `noseq` and `nodmx` parameters
    are not implemented.

    """
    if fs == 1:
        data[..., head:] = sol_boxcar(data[..., head:], w=fl * 2 + 1)
    elif fs == 2:
        data[..., head:] = sol_sine(data[..., head:], w=fl * 2 + 1)
    elif fs == 3:
        data[..., head:] = sol_sine2(data[..., head:], w=fl * 2 + 1)
    else:
        raise ValueError("fs must be 1, 2 or 3")
    return data

# def ext(data, x1="default", xn="default", y1="default", yn="default",
#     round=1): #, left=False, right=False, mid=False, pow2=False):

#     # store old sizes
#     old_x = float(data.shape[-1])
#     if data.ndim == 2:
#         old_y = float(data.shape[0])
    
#     # slice find limits
#     if x1 == "default":
#         x_min = 0
#     else:
#         x_min = np.round(x1) - 1

#     if xn == "default":
#         x_max = data.shape[-1]
#     else:
#         x_max = np.round(xn)

#     # if left:
#     #     x_min = 0
#     #     x_max = int(data.shape[-1] / 2)

#     # if right:
#     #     x_min = int(data.shape[-1] / 2)
#     #     x_max = data.shape[-1]

#     # if mid:
#     #     x_min = int(data.shape[-1] / 4)
#     #     x_max = int(3 * data.shape[-1] / 4)

#     r_x = round

#     if pow2 and (x1 != "default" or xn != "default"):
#         r_x = 2 ** np.ceil(np.log2(x_max - x_min))

#     # round size to be multiple of r_x when axis is cut
#     if x1 != "default" or xn != "default":
#         remain_x = (x_min - x_max) % r_x     # -len_x%r_x
#         x_min = x_min - np.floor(remain_x / 2)
#         x_max = x_max + remain_x - np.floor(remain_x / 2)

#     if x_min < 0:
#         x_max = x_max - x_min
#         x_min = 0.0

#     if x_max > data.shape[-1]:
#         x_min = x_min - (x_max - data.shape[-1])
#         x_max = data.shape[-1]

#     if data.ndim == 2:  # 2D array so we also have to modify y
#         if y1 == "default":
#             y_min = 0
#         else:
#             y_min = np.round(y1) - 1

#         if yn == "default":
#             y_max = data.shape[0]
#         else:
#             y_max = np.round(yn)

#         r_y = round

#         if pow2:
#             r_y = 2 ** np.ceil(np.log2(y_max - y_min))

#         # round only when axis is cut
#         if y1 != "default" or yn != "default":
#             remain_y = (y_min - y_max) % r_y
#             y_min = y_min - np.floor(remain_y / 2)
#             y_max = y_max + remain_y - np.floor(remain_y / 2)

#         if y_min < 0:
#             y_max = y_max - y_min
#             y_min = 0.0

#         if y_max > data.shape[0]:
#             y_min = y_min - (y_max - data.shape[0])
#             y_min = data.shape[0]

#         # print("ymin:",y_min,"ymax:",y_max)
#         # print("xmin:",x_min,"xmax:",x_max)

#         data = data[int(y_min):int(y_max), int(x_min):int(x_max)]

#     else:       # 1D Array
#         data = data[int(x_min):int(x_max)]
    
#     return data
    