import numpy as np
from scipy import special

def spherical_radial_function(c, n, z, derivative=False):
    """
    Calculate spherical radial functions.

    where c = 1 and c = 2 indicate standing waves,
    while c = 3 represents an out-ward travelling wave,
    and c = 4 an inward travelling wave.
    
    Parameters
    ----------
    c : int
        Type of spherical function:
        1 - spherical Bessel function
        2 - spherical Neumann function
        3 - spherical Hankel function of the first kind
        4 - spherical Hankel function of the second kind
    n : int
        Order of the function.
    z : float or array-like
        Argument of the function.
    derivative : bool, optional
        If True, the value of the derivative (rather than the function itself) is returned.
    
    Returns
    -------
    Result of the spherical function
    """
    match c:
        case 1:  # spherical Bessel function
            return special.spherical_jn(n, z, derivative)
        case 2:  # spherical Neumann function
            return special.spherical_yn(n, z, derivative)
        case 3:  # spherical Hankel function of the first kind
            return special.spherical_jn(n, z, derivative) + 1j * special.spherical_yn(n, z, derivative)
        case 4:  # spherical Hankel function of the second kind
            return special.spherical_jn(n, z, derivative) - 1j * special.spherical_yn(n, z, derivative)
        case _:
            raise ValueError("c must be 1, 2, 3, or 4.")

def associated_legendre_function_sequence(m, n, z, normalized=False):
    """
    Compute the sequence of associated Legendre functions.
    
    This is the associated Legendre function for all 0..m orders and 0..n degrees.
    
    Parameters
    ----------
    m : int
        Order (must be non-negative integer).
    n : int
        Degree (must be non-negative integer).
    z : float or array-like
        Argument
    normalized : bool, optional
        If True, the value of the normalized associated Legendre function is returned.
    
    Returns
    -------
    Pmn_z : (m+1, n+1) array
        Values for all orders 0..m and degrees 0..n

    Pmn_d_z : (m+1, n+1) array
        Derivatives for all orders 0..m and degrees 0..n
    """
    if m < 0:
        raise ValueError(f"Order m={m} must be non-negative")
    if n < 0:
        raise ValueError(f"Degree n={n} must be non-negative")
    
    if normalized:
        ms = np.arange(0, m + 1)[:, np.newaxis]
        ns = np.arange(0, n + 1)[np.newaxis, :]
        norm = np.sqrt( (2 * ns + 1) / 2 * special.factorial(ns - ms) / special.factorial(ns + ms) )
        norm = norm.reshape(norm.shape + (1,) * z.ndim)
        Pmn_z , Pmn_d_z = special.lpmn(m, n, z)
        return norm * Pmn_z, norm * Pmn_d_z
    
    return special.lpmn(m, n, z)

def spherical_power_norm(m, n):
    """
    Compute the power normalization
    
    Parameters
    ----------
    m : ndarray
        Order (must be non-negative integer).
    n : ndarray
        Degree (must be non-negative integer).
    
    Returns
    -------
    power_norm : ndarray
        The power normalization
    """
    A = 1 / np.sqrt(2 * np.pi)    # shape () → broadcasts

    # Handle n=0 safely
    B = np.zeros_like(n, dtype=float)
    mask = n > 0
    B[mask] = 1.0 / np.sqrt(n[mask] * (n[mask] + 1))

    # Condon-Shortley phase (safe for m=0)
    C = (-1.0) ** m               # shape (len(m), 1) → broadcasts

    return A * B * C











def spherical_scalar_wave_equation(wavelength, c, max_n, r, theta, phi):
    """
    Solve the scalar wave equation in spherical coordinates.
    
    Parameters
    ----------
    wavelength : float
        Wavelength of the wave. Must be positive.
    c : int
        Type of spherical radial function:
        1 - spherical Bessel function j_n(kr) (regular at origin)
        2 - spherical Neumann function y_n(kr) (singular at origin)
        3 - spherical Hankel function of the first kind h_n^(1)(kr)
        4 - spherical Hankel function of the second kind h_n^(2)(kr)
    max_n : int
        Maximum nth degree to include.
    r : float or array-like
        Radial coordinate (distance from origin). Must be non-negative.
    theta : float or array-like
        Polar angle (colatitude) in radians. Range: [0, π].
        0 = North pole, π/2 = equator, π = South pole.
    phi : float or array-like
        Azimuthal angle in radians. Range: [0, 2π) typically.
    
    Returns
    -------
    np.ndarray
        Shape: (2 * m + 1, n + 1, n_theta, n_phi) for all orders -m..m and degrees 0..n
        m.shape: 0.,  1.,  2., ..., -3., -2., -1.
    """
    if wavelength <= 0:
        raise ValueError(f"Wavelength must be positive, got {wavelength}")
    if np.any(r < 0):
        raise ValueError("Radial coordinate r must be non-negative")

    n_theta, n_phi = r.shape
    m = n = max_n

    k = 2 * np.pi / wavelength
    kr = k * r

    cos_theta = np.cos(theta)
    
    ms = np.concatenate([np.arange(m+1), np.arange(-m, 0)])
    ms = ms.reshape((2*m+1, 1) + (1,) * r.ndim)

    ns = np.arange(0, n+1)
    ns = ns.reshape((1, n+1) + (1,) * r.ndim)

    power_norm = spherical_power_norm(ms, ns)

    Z_values = spherical_radial_function(c, ns, kr)

    P_values, P_derivs = associated_legendre_function_sequence(m, n, cos_theta, normalized=True)
    P_values = np.concatenate([P_values, P_values[1:][::-1]])

    exp_phi = np.exp(1j * ms * phi)

    result = power_norm * Z_values * P_values * exp_phi
    assert result.shape == (2 * m + 1, n + 1, n_theta, n_phi)

    return result

def spherical_scalar_wave_coefficients(field_data, r, theta, phi, wavelength, c, max_n):
    """
    Find coefficients of a spherical field.
    
    Parameters
    ----------
    field_data : 2D ndarray, complex
        Field values, shape (n_theta, n_phi)
    r : 2D ndarray
        Radial distance, shape (n_theta, n_phi)
    theta : 2D ndarray
        polar angle, 0 <= theta <= pi, shape (n_theta, n_phi)
    phi : 2D ndarray
        azimuthal angle, 0 <= theta <= 2 pi, shape (n_theta, n_phi)
    wavelength : float
        Wavelength for the radial functions.
    c : float
        Type of radial function.
        c = 1 - spherical Bessel function
        c = 2 - spherical Neumann function
        c = 3 - spherical Hankel function of the first kind
        c = 4 - spherical Hankel function of the second kind
    max_n : int
        Maximum nth degree to include.
    
    Returns
    -------
    coefficients : ndarray, complex
        shape (2 * max_n + 1, max_n + 1)
    """
    field_data = np.asarray(field_data, dtype=complex)
    r          = np.full_like(field_data, r) if isinstance(r, float) else np.asarray(r)
    theta      = np.asarray(theta)
    phi        = np.asarray(phi)

    assert field_data.shape == r.shape == theta.shape == phi.shape,\
        f"{field_data.shape} != {r.shape} != {theta.shape} != {phi.shape}"

    wave = spherical_scalar_wave_equation(
        wavelength, c, max_n, r, theta, phi
    )
    # Shape: (2 * m + 1, n + 1, n_theta, n_phi)

    weights = np.sin(theta) # try to solve high value at poles

    coeffs = np.zeros(shape=(2 * max_n + 1, max_n + 1), dtype=complex)

    for n in range(1, max_n + 1):
        for m in range(-n, n + 1):

            basis = wave[m][n] # Shape: (n_theta, n_phi)
            
            coeff = np.sum(weights * field_data * basis.conj())
            
            least_squares = np.sum(weights * np.abs(basis)**2)
            if np.abs(least_squares) > 1e-14:
                coeff /= least_squares

            coeffs[m][n] = coeff

    return coeffs

def spherical_scalar_wave_reconstruct(coefficients, r, theta, phi, wavelength, c):
    """
    Reconstruct field from spherical coefficients.
    
    Parameters
    ----------
    coefficients : ndarray
        From spherical_scalar_wave_coefficients.
    r : 2D ndarray
        Radial distance, shape (n_theta, n_phi)
    theta : 2D ndarray
        polar angle, 0 <= theta <= pi, shape (n_theta, n_phi)
    phi : 2D ndarray
        azimuthal angle, 0 <= theta <= 2 pi, shape (n_theta, n_phi)
    wavelength : float
        Wavelength for the radial functions.
    c : int
        Type of radial function.
    max_n : int
        Maximum nth degree to include.
    
    Returns
    -------
    reconstructed_field : array-like
        Field reconstructed from the coefficients
    """
    theta = np.asarray(theta)
    phi   = np.asarray(phi)
    r     = np.full_like(phi, r) if isinstance(r, float) else np.asarray(r)

    assert r.shape == theta.shape == phi.shape

    assert coefficients.ndim == 2
    assert (coefficients.shape[0] - 1) // 2 == coefficients.shape[1] - 1
    max_n = coefficients.shape[1] - 1
    assert max_n > 0

    wave = spherical_scalar_wave_equation(
        wavelength, c, max_n, r, theta, phi
    )

    reconstructed = np.zeros_like(r, dtype=complex)
    
    for n in range(1, max_n + 1):
        for m in range(-n, n + 1):
            reconstructed += coefficients[m][n] * wave[m][n]
    
    return reconstructed










def spherical_vector_wave_equation(wavelength, c, max_n, r, theta, phi):
    """
    Compute vector spherical wave functions M and N.
    These are solutions to the vector Helmholtz equation in spherical coordinates.
    
    Parameters
    ----------
    wavelength : float
        Wavelength of the wave. Must be positive.
    c : int
        Type of spherical radial function:
        1 - spherical Bessel function j_n(kr) (regular at origin)
        2 - spherical Neumann function y_n(kr) (singular at origin)
        3 - spherical Hankel function of the first kind h_n^(1)(kr)
        4 - spherical Hankel function of the second kind h_n^(2)(kr)
    max_n : int
        Maximum nth degree to include.
    r : 2D ndarray
        Radial distance, shape (n_theta, n_phi)
    theta : 2D ndarray
        polar angle, 0 <= theta <= pi, shape (n_theta, n_phi)
    phi : 2D ndarray
        azimuthal angle, 0 <= theta <= 2 pi, shape (n_theta, n_phi)
    
    Returns
    -------
        M : np.ndarray
            Shape: (3, 2 * m + 1, n + 1, n_theta, n_phi) for all orders -m..m and degrees 0..n
            m.shape: 0.,  1.,  2., ..., -3., -2., -1.
        N : np.ndarray
            Shape: (3, 2 * m + 1, n + 1, n_theta, n_phi) for all orders -m..m and degrees 0..n
            m.shape: 0.,  1.,  2., ..., -3., -2., -1.
    """
    # Input validation
    if max_n < 0:
        raise ValueError(f"max_n degree must be non-negative integer")
    if wavelength <= 0:
        raise ValueError(f"Wavelength must be positive, got {wavelength}")
    if np.any(r < 0):
        raise ValueError("Radial coordinate r must be non-negative")

    # wave number
    k = 2 * np.pi / wavelength
    kr = k * r
    _kr = 1 / kr

    m = n = max_n

    # pre-compute trigo
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    
    ms = np.concatenate([np.arange(m+1), np.arange(-m, 0)])
    ms = ms.reshape((2*m+1, 1) + (1,) * r.ndim)

    ns = np.arange(0, n+1)
    ns = ns.reshape((1, n+1) + (1,) * r.ndim)

    # for all orders 0..m and degrees 0..n
    P_values, P_derivs = associated_legendre_function_sequence(m, n, cos_theta, normalized=True)
    P_values = np.concatenate([P_values, P_values[1:][::-1]])
    P_derivs = np.concatenate([P_derivs, P_derivs[1:][::-1]])
    assert P_values.shape == (2*m+1, n+1, *theta.shape)
    assert P_derivs.shape == (2*m+1, n+1, *theta.shape)

    # for all orders -m..m and degrees 0..n
    dP_dtheta = -sin_theta * P_derivs.clip(None, 1e14) # prevent 0 * Inf = NaN
    assert dP_dtheta.shape == (2*m+1, n+1, *theta.shape)

    # for all orders -m..m and degrees 0..n
    P_sintheta = 1j * ms * P_values / sin_theta.clip(1e-14, None) # prevent divide by 0
    assert P_sintheta.shape == (2*m+1, n+1, *theta.shape)

    # for all degrees 0..n
    Z_values = spherical_radial_function(c, ns, kr)
    Z_derivs = spherical_radial_function(c, ns, kr, derivative=True)
    dZ_dkr = kr * Z_derivs + Z_values
    assert dZ_dkr.shape == (1, n+1, *r.shape)

    # for all degrees 0..n
    n_kr = ns * (ns + 1) / kr
    assert n_kr.shape == (1, n+1, *r.shape)

    # for all orders -m..m
    exp_phi = np.exp(1j * ms * phi)
    assert exp_phi.shape == (2*m+1, 1, *phi.shape)

    # for all orders -m..m and degrees 0..n 
    power_norm = spherical_power_norm(ms, ns)
    power_norm = power_norm.reshape((2*m+1, n+1) + (1,) * r.ndim)

    shape = (3, 2 * m + 1, n + 1, *r.shape)
    M = np.zeros(shape, dtype=complex)
    N = np.zeros(shape, dtype=complex)

    M_theta = power_norm * Z_values * P_sintheta * exp_phi
    M_phi   = power_norm * -Z_values * dP_dtheta * exp_phi

    N_r     = power_norm * n_kr * Z_values * P_values * exp_phi
    N_theta = power_norm * _kr * dZ_dkr * dP_dtheta * exp_phi
    N_phi   = power_norm * _kr * dZ_dkr * P_sintheta * exp_phi

    M[1] = M_theta
    M[2] = M_phi

    N[0] = N_r
    N[1] = N_theta
    N[2] = N_phi

    return M, N

def spherical_vector_wave_coefficients(E_theta, E_phi, r, theta, phi, wavelength, c, max_n):
    """
    Find coefficients of a spherical field.
    
    Parameters
    ----------
    E_theta : 2D ndarray, complex
        Tangential field components, shape (n_theta, n_phi).
    E_phi : 2D ndarray, complex
        Tangential field components, shape (n_theta, n_phi).
    r : 2D ndarray
        Radial distance, shape (n_theta, n_phi)
    theta : 2D ndarray
        polar angle, 0 <= theta <= pi, shape (n_theta, n_phi)
    phi : 2D ndarray
        azimuthal angle, 0 <= theta <= 2 pi, shape (n_theta, n_phi)
    wavelength : float
        Wavelength for the radial functions.
    c : int
        Type of radial function.
        c = 1 - spherical Bessel function
        c = 2 - spherical Neumann function
        c = 3 - spherical Hankel function of the first kind
        c = 4 - spherical Hankel function of the second kind
    max_n : int
        Maximum nth degree to include.
    
    Returns
    -------
    coefficients : ndarray, complex
        shape (2, 2 * max_n + 1, max_n + 1)
    """
    E_theta = np.asarray(E_theta, dtype=complex)
    E_phi   = np.asarray(E_phi, dtype=complex)
    theta   = np.asarray(theta)
    phi     = np.asarray(phi)
    r       = np.full_like(phi, r) if isinstance(r, float) else np.asarray(r)

    assert E_theta.shape == E_phi.shape == r.shape == theta.shape == phi.shape,\
        f"{E_theta.shape} != {E_phi.shape} != {r.shape} != {theta.shape} != {phi.shape}"

    M, N = spherical_vector_wave_equation(
        wavelength=wavelength, c=c, max_n=max_n, r=r, theta=theta, phi=phi
    )

    weights = np.sin(theta) # try to solve high value at poles

    coefficients = np.zeros(shape=(2, 2 * max_n + 1, max_n + 1), dtype=complex)

    for n in range(1, max_n + 1):
        for m in range(-n, n + 1):

            m_theta = M[1][m][n]
            m_phi   = M[2][m][n]

            n_theta = N[1][m][n]
            n_phi   = N[2][m][n]
            
            coef_a = np.sum(weights * E_theta * m_theta.conj()) \
                   + np.sum(weights * E_phi * m_phi.conj())
            norm_m = np.sum(weights * np.abs(m_theta)**2) \
                   + np.sum(weights * np.abs(m_phi)**2)
            if np.abs(norm_m) > 1e-14:
                coef_a /= norm_m 

            coef_b = np.sum(weights * E_theta * n_theta.conj()) \
                   + np.sum(weights * E_phi * n_phi.conj())
            norm_n = np.sum(weights * np.abs(n_theta)**2) \
                   + np.sum(weights * np.abs(n_phi)**2)
            if np.abs(norm_n) > 1e-14:
                coef_b /= norm_n

            coefficients[0][m][n] = coef_a
            coefficients[1][m][n] = coef_b
    
    return coefficients

def spherical_vector_wave_reconstruct(coefficients, r, theta, phi, wavelength, c):
    """
    Reconstruct field from spherical coefficients.
    
    Parameters
    ----------
    coefficients : ndarray
        From spherical_scalar_wave_coefficients.
    r : 2D ndarray
        Radial distance, shape (n_theta, n_phi)
    theta : 2D ndarray
        polar angle, 0 <= theta <= pi, shape (n_theta, n_phi)
    phi : 2D ndarray
        azimuthal angle, 0 <= theta <= 2 pi, shape (n_theta, n_phi)
    wavelength : float
        Wavelength for the radial functions.
    c : int
        Type of radial function.
    max_n : int
        Maximum nth degree to include.
    
    Returns
    -------
    reconstructed_field : ndarray
        shape (3, n_theta, n_phi) in r, theta, phi order.
    """
    theta = np.asarray(theta)
    phi   = np.asarray(phi)
    r     = np.full_like(phi, r) if isinstance(r, float) else np.asarray(r)

    assert r.shape == theta.shape == phi.shape

    assert coefficients.ndim == 3
    assert coefficients.shape[0] == 2
    assert (coefficients.shape[1] - 1) // 2 == coefficients.shape[2] - 1
    max_n = coefficients.shape[2] - 1
    assert max_n > 0
    
    M, N = spherical_vector_wave_equation(
        wavelength=wavelength, c=c, max_n=max_n, r=r, theta=theta, phi=phi
    )

    reconstructed = np.zeros((3, *r.shape), dtype=complex)
    for n in range(1, max_n + 1):
        for m in range(-n, n + 1):
            a = coefficients[0][m][n]
            b = coefficients[1][m][n]
            reconstructed[0] += a * M[0][m][n] + b * N[0][m][n]
            reconstructed[1] += a * M[1][m][n] + b * N[1][m][n]
            reconstructed[2] += a * M[2][m][n] + b * N[2][m][n]

    return reconstructed