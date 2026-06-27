"""
PyTorch implementation of Radon and inverse Radon transforms.
Fully vectorized, supports (B, C, H, W) input and GPU acceleration.

Reference: scikit-image radon_transform.py
"""

import torch
import torch.nn.functional as F
import math
import warnings


def radon(image, theta=None, circle=True):
    """Radon transform (forward projection).

    Parameters
    ----------
    image : torch.Tensor
        Input image of shape (B, C, H, W) or (H, W). H and W must be equal
        (square) after padding/cropping.
    theta : torch.Tensor, optional
        Projection angles in degrees. If None, defaults to torch.arange(180).
    circle : bool, optional
        If True, crop the image to the inscribed circle and assume image is
        zero outside.

    Returns
    -------
    sinogram : torch.Tensor
        Radon transform of shape (B, C, N_det, N_angles).
    """
    # --- Input normalization ---
    if image.dim() == 2:
        image = image.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    elif image.dim() == 3:
        image = image.unsqueeze(1)  # (B, 1, H, W) or (1, C, H, W)
    elif image.dim() == 4:
        pass
    else:
        raise ValueError(f'Expected 2D-4D input, got {image.dim()}D')

    B, C, H, W = image.shape
    device = image.device
    dtype = image.dtype

    if theta is None:
        theta = torch.arange(180, device=device, dtype=dtype)
    else:
        theta = theta.to(device=device, dtype=dtype)

    theta_rad = torch.deg2rad(theta)  # (N_angles,)
    N_angles = len(theta_rad)

    # --- Padding / cropping to square ---
    if circle:
        shape_min = min(H, W)
        if H != W:
            excess_h = H - shape_min
            excess_w = W - shape_min
            h_start = int(math.ceil(excess_h / 2))
            w_start = int(math.ceil(excess_w / 2))
            image = image[:, :, h_start:h_start + shape_min, w_start:w_start + shape_min]
        H_sq = shape_min
        W_sq = shape_min
    else:
        diagonal = math.sqrt(2) * max(H, W)
        pad_h = int(math.ceil(diagonal - H))
        pad_w = int(math.ceil(diagonal - W))
        new_h = H + pad_h
        new_w = W + pad_w
        new_center_h = new_h // 2
        new_center_w = new_w // 2
        old_center_h = H // 2
        old_center_w = W // 2
        pad_h_before = new_center_h - old_center_h
        pad_w_before = new_center_w - old_center_w
        pad_h_after = pad_h - pad_h_before
        pad_w_after = pad_w - pad_w_before
        image = F.pad(image, (pad_w_before, pad_w_after, pad_h_before, pad_h_after),
                      mode='constant', value=0)
        H_sq = new_h
        W_sq = new_w

    assert H_sq == W_sq, "Padded image must be square"
    N_det = H_sq

    # --- Build rotation grid manually (pixel-coordinate convention) ---
    # scikit-image warp: output[p] = input[R @ p] where R is rotation by -θ
    # R = [[cos,  sin,  tx],   tx = -c*(cos+sin-1)
    #      [-sin, cos,  ty],   ty = -c*(cos-sin-1)
    #      [0,    0,   1]]
    # For output pixel (i, j), input pixel = (cos*j + sin*i + tx, -sin*j + cos*i + ty)
    # We compute this in normalized [-1, 1] coordinates for grid_sample.
    cos_a = torch.cos(theta_rad)   # (N_angles,)
    sin_a = torch.sin(theta_rad)   # (N_angles,)
    center = H_sq // 2

    # Create pixel coordinate grid
    ii, jj = torch.meshgrid(
        torch.arange(H_sq, device=device, dtype=dtype),
        torch.arange(W_sq, device=device, dtype=dtype),
        indexing='ij'
    )  # (H_sq, W_sq) each

    # Centered coordinates
    i_c = ii - center  # (H_sq, W_sq)
    j_c = jj - center  # (H_sq, W_sq)

    # For each angle, compute input pixel coordinates
    # j_in = cos*j_c + sin*i_c + center  (column = x)
    # i_in = -sin*j_c + cos*i_c + center (row = y)
    # Shape: (N_angles, H_sq, W_sq)
    j_in = cos_a.view(-1, 1, 1) * j_c.unsqueeze(0) + sin_a.view(-1, 1, 1) * i_c.unsqueeze(0) + center
    i_in = -sin_a.view(-1, 1, 1) * j_c.unsqueeze(0) + cos_a.view(-1, 1, 1) * i_c.unsqueeze(0) + center

    # Normalize to [-1, 1] for grid_sample (x=column, y=row)
    j_norm = 2.0 * j_in / (W_sq - 1) - 1.0
    i_norm = 2.0 * i_in / (H_sq - 1) - 1.0

    # grid_sample expects (x, y) = (column, row) ordering
    grid = torch.stack([j_norm, i_norm], dim=-1)  # (N_angles, H_sq, W_sq, 2)

    # --- Apply rotations to all (B, C) elements ---
    # Reshape image: (B, C, H, W) -> (B*C, 1, H, W)
    img_flat = image.reshape(B * C, 1, H_sq, W_sq)

    # Repeat for each angle: (B*C*N_angles, 1, H_sq, W_sq)
    img_rep = img_flat.repeat_interleave(N_angles, dim=0)

    # Repeat grid: (B*C*N_angles, H_sq, W_sq, 2)
    grid_rep = grid.repeat(B * C, 1, 1, 1)

    # grid_sample: (B*C*N_angles, 1, H_sq, W_sq)
    rotated = F.grid_sample(img_rep, grid_rep, mode='bilinear',
                            padding_mode='zeros', align_corners=True)

    # Sum along the y-axis (dim=2, the H dimension) to get projections
    # (B*C*N_angles, 1, W_sq)
    sinogram_flat = rotated.sum(dim=2)

    # Reshape to (B, C, N_angles, W_sq) -> (B, C, W_sq, N_angles)
    sinogram = sinogram_flat.reshape(B, C, N_angles, W_sq)
    sinogram = sinogram.permute(0, 1, 3, 2)  # (B, C, N_det, N_angles)

    return sinogram


def _sinogram_circle_to_square(sinogram):
    """Pad sinogram to square size for circle reconstruction."""
    # sinogram: (..., N_det, N_angles)
    N_det = sinogram.shape[-2]
    diagonal = int(math.ceil(math.sqrt(2) * N_det))
    pad = diagonal - N_det
    old_center = N_det // 2
    new_center = diagonal // 2
    pad_before = new_center - old_center
    pad_after = pad - pad_before
    return F.pad(sinogram, (0, 0, pad_before, pad_after), mode='constant', value=0)


def _get_fourier_filter(size, filter_name, device, dtype):
    """Construct the Fourier filter (same as scikit-image).

    Parameters
    ----------
    size : int
        Filter size. Must be even.
    filter_name : str
        One of 'ramp', 'shepp-logan', 'cosine', 'hamming', 'hann', or None.
    """
    # Build the discrete ramp filter in spatial domain
    n = torch.cat([
        torch.arange(1, size // 2 + 1, 2, device=device),
        torch.arange(size // 2 - 1, 0, -2, device=device),
    ]).to(dtype)
    f = torch.zeros(size, device=device, dtype=dtype)
    f[0] = 0.25
    f[1::2] = -1.0 / (math.pi * n) ** 2

    # FFT to get frequency-domain ramp filter
    fourier_filter = 2.0 * torch.real(torch.fft.fft(f))

    if filter_name == "ramp":
        pass
    elif filter_name == "shepp-logan":
        omega = math.pi * torch.fft.fftfreq(size, device=device).to(dtype)[1:]
        fourier_filter[1:] *= torch.sin(omega) / omega
    elif filter_name == "cosine":
        freq = torch.linspace(0, math.pi, size, device=device, dtype=dtype)
        cosine_filter = torch.fft.fftshift(torch.sin(freq))
        fourier_filter *= cosine_filter
    elif filter_name == "hamming":
        hamming = torch.hamming_window(size, periodic=False, device=device, dtype=dtype)
        fourier_filter *= torch.fft.fftshift(hamming)
    elif filter_name == "hann":
        hann = torch.hann_window(size, periodic=False, device=device, dtype=dtype)
        fourier_filter *= torch.fft.fftshift(hann)
    elif filter_name is None:
        fourier_filter[:] = 1.0

    return fourier_filter.unsqueeze(-1)  # (size, 1)


def iradon(
    radon_image,
    theta=None,
    output_size=None,
    filter_name="ramp",
    interpolation="linear",
    circle=True,
):
    """Inverse Radon transform (Filtered Back Projection).

    Parameters
    ----------
    radon_image : torch.Tensor
        Sinogram of shape (B, C, N_det, N_angles) or (N_det, N_angles).
    theta : torch.Tensor, optional
        Reconstruction angles in degrees. Default: evenly spaced 0..180.
    output_size : int, optional
        Size of the reconstructed square image.
    filter_name : str, optional
        Filter: 'ramp', 'shepp-logan', 'cosine', 'hamming', 'hann', or None.
    interpolation : str, optional
        'linear' or 'nearest' (grid_sample mode).
    circle : bool, optional
        If True, assume reconstruction is zero outside the inscribed circle.

    Returns
    -------
    reconstructed : torch.Tensor
        Reconstructed image of shape (B, C, output_size, output_size).
    """
    # --- Input normalization ---
    if radon_image.dim() == 2:
        radon_image = radon_image.unsqueeze(0).unsqueeze(0)  # (1, 1, N_det, N_angles)
    elif radon_image.dim() == 3:
        radon_image = radon_image.unsqueeze(1)  # (B, 1, N_det, N_angles)
    elif radon_image.dim() == 4:
        pass
    else:
        raise ValueError(f'Expected 2D-4D input, got {radon_image.dim()}D')

    B, C, N_det, N_angles = radon_image.shape
    device = radon_image.device
    dtype = radon_image.dtype

    if theta is None:
        theta = torch.linspace(0, 180, N_angles, device=device, dtype=dtype)
    else:
        theta = theta.to(device=device, dtype=dtype)

    if len(theta) != N_angles:
        raise ValueError(
            f"Theta length ({len(theta)}) does not match number of "
            f"projections ({N_angles})"
        )

    if interpolation not in ('linear', 'nearest'):
        raise ValueError(f"Unknown interpolation: {interpolation}")
    grid_mode = 'bilinear' if interpolation == 'linear' else 'nearest'

    if filter_name not in ('ramp', 'shepp-logan', 'cosine', 'hamming', 'hann', None):
        raise ValueError(f"Unknown filter: {filter_name}")

    img_shape = N_det

    if output_size is None:
        if circle:
            output_size = img_shape
        else:
            output_size = int(math.floor(math.sqrt(img_shape ** 2 / 2.0)))

    if circle:
        radon_image = _sinogram_circle_to_square(radon_image)
        img_shape = radon_image.shape[-2]

    # --- FFT padding to next power of 2 ---
    projection_size_padded = max(64, int(2 ** math.ceil(math.log2(2 * img_shape))))
    pad_amount = projection_size_padded - img_shape
    # Pad along detector dimension (dim=-2): (0, 0, 0, pad_amount) for last two dims
    img_padded = F.pad(radon_image, (0, 0, 0, pad_amount), mode='constant', value=0)

    # --- Fourier filter ---
    fourier_filter = _get_fourier_filter(projection_size_padded, filter_name, device, dtype)
    # fourier_filter: (projection_size_padded, 1)

    # FFT along detector dimension (dim=-2)
    projection_fft = torch.fft.fft(img_padded, dim=-2)
    projection_fft = projection_fft * fourier_filter.unsqueeze(0).unsqueeze(0)  # broadcast
    radon_filtered = torch.real(torch.fft.ifft(projection_fft, dim=-2))
    radon_filtered = radon_filtered[..., :img_shape, :]  # trim padding

    # --- Back-projection (fully vectorized) ---
    theta_rad = torch.deg2rad(theta)  # (N_angles,)
    cos_a = torch.cos(theta_rad)  # (N_angles,)
    sin_a = torch.sin(theta_rad)  # (N_angles,)
    radius = output_size // 2

    # Create reconstruction pixel grid
    y = torch.arange(output_size, device=device, dtype=dtype) - radius  # (H_out,)
    x = torch.arange(output_size, device=device, dtype=dtype) - radius  # (W_out,)
    yy, xx = torch.meshgrid(y, x, indexing='ij')  # (H_out, W_out) each

    # For each angle, compute t = x * cos(θ) - y * sin(θ)
    # xx: (H_out, W_out), cos_a: (N_angles,) -> (N_angles, H_out, W_out)
    # yy: (H_out, W_out), sin_a: (N_angles,) -> (N_angles, H_out, W_out)
    t = xx.unsqueeze(0) * cos_a.view(-1, 1, 1) - yy.unsqueeze(0) * sin_a.view(-1, 1, 1)
    # t: (N_angles, H_out, W_out) - detector positions in pixel units

    # Normalize t to [-1, 1] for grid_sample
    # Detector index = t + img_shape // 2, range [0, img_shape-1]
    # With align_corners=True: pixel k -> 2*k/(N-1) - 1
    t_idx = t + img_shape // 2  # (N_angles, H_out, W_out)
    t_norm = 2.0 * t_idx / (img_shape - 1) - 1.0  # (N_angles, H_out, W_out)

    # Angle index normalized to [-1, 1]
    angle_idx = torch.arange(N_angles, device=device, dtype=dtype)
    angle_norm = 2.0 * angle_idx / (N_angles - 1) - 1.0  # (N_angles,)

    # Build grid: (N_angles, H_out, W_out, 2) where dim 2 is (x=angle, y=detector)
    grid = torch.stack([
        angle_norm.view(-1, 1, 1).expand(N_angles, output_size, output_size),  # x (angle)
        t_norm,  # y (detector)
    ], dim=-1)  # (N_angles, H_out, W_out, 2)

    # Prepare sinogram for grid_sample: (B, C, N_det, N_angles) -> (B*C, 1, img_shape, N_angles)
    sino_flat = radon_filtered.reshape(B * C, 1, img_shape, N_angles)

    # Expand for all angles: (B*C*N_angles, 1, img_shape, N_angles)
    sino_rep = sino_flat.repeat_interleave(N_angles, dim=0)

    # Expand grid: (B*C*N_angles, H_out, W_out, 2)
    grid_rep = grid.unsqueeze(0).repeat(B * C, 1, 1, 1, 1)  # (B*C, N_angles, H_out, W_out, 2)
    grid_rep = grid_rep.reshape(B * C * N_angles, output_size, output_size, 2)

    # Sample: (B*C*N_angles, 1, H_out, W_out)
    backproj = F.grid_sample(sino_rep, grid_rep, mode=grid_mode,
                             padding_mode='zeros', align_corners=True)

    # Reshape and sum over angles
    # (B*C*N_angles, 1, H_out, W_out) -> (B, C, N_angles, H_out, W_out)
    backproj = backproj.reshape(B, C, N_angles, output_size, output_size)
    reconstructed = backproj.sum(dim=2)  # (B, C, H_out, W_out)

    # --- Circle mask ---
    if circle:
        dist = xx ** 2 + yy ** 2  # (H_out, W_out)
        mask = dist > radius ** 2
        reconstructed = reconstructed * (~mask).unsqueeze(0).unsqueeze(0).to(dtype=dtype)

    # --- Scale factor ---
    reconstructed = reconstructed * math.pi / (2 * N_angles)

    return reconstructed


def order_angles_golden_ratio(theta):
    """Order angles by golden ratio method (same as scikit-image).

    Parameters
    ----------
    theta : torch.Tensor
        Projection angles in degrees.

    Yields
    ------
    index : int
        Indices into theta in golden ratio order.
    """
    interval = 180
    golden_ratio = (1 + math.sqrt(5)) / 2

    theta_np = theta.detach().cpu().numpy()
    remaining_indices = list(range(len(theta_np)))
    remaining_indices.sort(key=lambda i: theta_np[i])

    angle = theta_np[remaining_indices[0]]
    yield remaining_indices.pop(0)

    angle_increment = interval / golden_ratio ** 2

    while remaining_indices:
        remaining_angles = theta_np[remaining_indices]
        angle = (angle + angle_increment) % interval
        index_above = int(torch.searchsorted(
            torch.as_tensor(remaining_angles), torch.tensor(angle)
        ).item())
        index_below = index_above - 1
        index_above %= len(remaining_indices)

        diff_below = abs(angle - remaining_angles[index_below])
        distance_below = min(diff_below % interval, diff_below % -interval)

        diff_above = abs(angle - remaining_angles[index_above])
        distance_above = min(diff_above % interval, diff_above % -interval)

        if distance_below < distance_above:
            yield remaining_indices.pop(index_below)
        else:
            yield remaining_indices.pop(index_above)