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

def associated_legendre_function(m, n, z, normalized=False):
    """
    Compute the associated Legendre function P_n^m(z).
    
    This is the associated Legendre function of nth degree and mth order.
    
    Parameters
    ----------
    m : int
        Order (must be non-negative and m ≤ n).
    n : int
        Degree (must be positive integer).
    z : float or array-like
        Argument
    normalized : bool, optional
        If True, the value of the normalized associated Legendre function is returned.
    
    Returns
    -------
    float or array-like
        Value of the associated Legendre function P_n^m(z).
    """
    if m < 0:
        raise ValueError(f"Order m={m} must be non-negative")
    if m > n:
        raise ValueError(f"Order m={m} must satisfy m ≤ n={n}")
    if n < 1:
        raise ValueError(f"Degree n={n} must be positive")
    
    if normalized:
        norm = np.sqrt( (2 * n + 1) / 2 * special.factorial(n - m) / special.factorial(n + m) )
        return norm * special.lpmv(m, n, z)

    return special.lpmv(m, n, z)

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
    m : int
        Order (must be non-negative integer).
    n : int
        Degree (must be non-negative integer).
    
    Returns
    -------
    power_norm : float
        The power normalization
    """
    if isinstance(m, np.ndarray) and isinstance(n, np.ndarray):

        assert m.ndim == 1
        assert n.ndim == 1

        m = m[:, np.newaxis]          # shape (len(m), 1)
        n = n[np.newaxis, :]          # shape (1, len(n))

        A = 1 / np.sqrt(2 * np.pi)    # shape () → broadcasts

        # Handle n=0 safely
        B = np.zeros_like(n, dtype=float)
        mask = n > 0
        B[mask] = 1.0 / np.sqrt(n[mask] * (n[mask] + 1))

        # Condon-Shortley phase (safe for m=0)
        C = (-1.0) ** m               # shape (len(m), 1) → broadcasts

        return A * B * C
    else:
        A = 1 / np.sqrt(2 * np.pi)
        B = 1 / np.sqrt(n * (n + 1))
        C = 1 if m == 0 else np.power(-m/np.abs(m), m)
        return A * B * C











def spherical_scalar_wave_equation(wavelength, c, m, n, r, theta, phi):
    """
    Solve the scalar wave equation in spherical coordinates.
    
    Parameters
    ----------
    wavelength : float
        Wavelength of the wave (in same units as r). Must be positive.
    c : int
        Type of spherical radial function:
        1 - spherical Bessel function j_n(kr) (regular at origin)
        2 - spherical Neumann function y_n(kr) (singular at origin)
        3 - spherical Hankel function of the first kind h_n^(1)(kr)
        4 - spherical Hankel function of the second kind h_n^(2)(kr)
    m : int
        Order (must be non-negative and m ≤ n).
    n : int
        Degree (must be positive integer).
    r : float or array-like
        Radial coordinate (distance from origin). Must be non-negative.
    theta : float or array-like
        Polar angle (colatitude) in radians. Range: [0, π].
        0 = North pole, π/2 = equator, π = South pole.
    phi : float or array-like
        Azimuthal angle in radians. Range: [0, 2π) typically.
    
    Returns
    -------
    float or array-like
        Value of the scalar wave function ψ(r,θ,φ) at the specified coordinates.
        The shape matches the broadcast shape of input arrays r, theta, phi.
    """
    if wavelength <= 0:
        raise ValueError(f"Wavelength must be positive, got {wavelength}")
    if np.any(r < 0):
        raise ValueError("Radial coordinate r must be non-negative")

    k = 2 * np.pi / wavelength

    power_norm = spherical_power_norm(m, n)
    z = spherical_radial_function(c, n, k * r)
    p_mn = associated_legendre_function(np.abs(m), n, np.cos(theta), normalized=True)
    phi_part = np.exp(1j * m * phi)

    return power_norm * z * p_mn * phi_part

def spherical_scalar_wave_coefficients(field_data, r, theta, phi, wavelength, c, max_n):
    """
    Find coefficients of a spherical field.
    
    Parameters
    ----------
    field_data : array-like, shape (N_points,)
        Field values ψ at N points.
    r, theta, phi : array-like, shape (N_points,)
        Coordinates of the N points.
    wavelength : float
        Wavelength for the radial functions.
    c : int
        Type of radial function.
    max_n : int
        Maximum nth degree to include.
    
    Returns
    -------
    coefficients : numpy structured array
        Structured array with fields:
        - 'm' : int, azimuthal quantum number
        - 'n' : int, principal quantum number  
        - 'coefficient' : complex, coefficient value
    """
    field_data = np.asarray(field_data, dtype=complex)
    r          = np.asarray(r)
    theta      = np.asarray(theta)
    phi        = np.asarray(phi)

    assert field_data.shape == r.shape == theta.shape == phi.shape,\
        f"{field_data.shape} != {r.shape} != {theta.shape} != {phi.shape}"

    # Define dtype for structured array
    dtype = np.dtype([
        ('m', np.int32),
        ('n', np.int32),
        ('coefficient', np.complex128),
    ])
    
    # Calculate total number of num_coefficients
    num_coefficients = sum(n + n + 1 for n in range(1, max_n + 1))
    coefficients = np.zeros(num_coefficients, dtype=dtype)
    
    weights = np.sin(theta) # try to solve high value at poles

    idx = 0
    for n in range(1, max_n + 1):
        for m in range(-n, n + 1):

            basis = spherical_scalar_wave_equation(
                wavelength, c, m, n, r, theta, phi
            )
            
            coefficient = np.sum(weights * field_data * basis.conj())
            
            least_squares = np.sum(weights * np.abs(basis)**2)
            if np.abs(least_squares) > 1e-14:
                coefficient /= least_squares

            coefficients[idx] = (m, n, coefficient)
            idx += 1
    
    return coefficients

def spherical_scalar_wave_reconstruct(coefficients, r, theta, phi, wavelength, c):
    """
    Reconstruct field from spherical coefficients.
    
    Parameters
    ----------
    coefficients : numpy structured array
        From spherical_scalar_wave_coefficients.
    r, theta, phi : array-like, shape (N_points,)
        Coordinates of the N points.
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
    r     = np.asarray(r)
    theta = np.asarray(theta)
    phi   = np.asarray(phi)

    assert r.shape == theta.shape == phi.shape
    
    reconstructed = np.zeros_like(r, dtype=complex)
    
    for m, n, coefficient in coefficients:
        if np.abs(coefficient) > 1e-14:  # Skip negligible coefficients
            wave = spherical_scalar_wave_equation(
                wavelength, c, m, n, r, theta, phi
            )
            reconstructed += coefficient * wave
    
    return reconstructed










def spherical_vector_wave_equation(wavelength, c, max_n, r, theta, phi):
    """
    Compute vector spherical wave functions M and N.
    These are solutions to the vector Helmholtz equation in spherical coordinates.
    
    Parameters
    ----------
    wavelength : float
        Wavelength of the wave (in same units as r). Must be positive.
    c : int
        Type of spherical radial function:
        1 - spherical Bessel function j_n(kr) (regular at origin)
        2 - spherical Neumann function y_n(kr) (singular at origin)
        3 - spherical Hankel function of the first kind h_n^(1)(kr)
        4 - spherical Hankel function of the second kind h_n^(2)(kr)
    is_even : bool
        even or odd, referring to the choice of the trigono-metric function in the φ-dependence.
    max_n : int
        Maximum nth degree to include.
    r : float or array-like
        Radial coordinate (distance from origin). Must be non-negative.
    theta : float or array-like
        Polar angle (colatitude) in radians. Range: [0, π].
        0 = North pole, π/2 = equator, π = South pole.
    phi : float or array-like
        Azimuthal angle in radians. Range: [0, 2π] typically.
    
    Returns
    -------
        M : np.ndarray
            Shape: (3, 2m + 1, n + 1) for all orders -m..m and degrees 0..n
        N : np.ndarray
            Shape: (3, 2m + 1, n + 1) for all orders -m..m and degrees 0..n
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
    
    ms = np.arange(-m, m+1)
    ms = ms.reshape((2*m+1, 1) + (1,) * r.ndim)

    ns = np.arange(0, n+1)
    ns = ns.reshape((1, n+1) + (1,) * r.ndim)

    # for all orders 0..m and degrees 0..n
    P_values, P_derivs = associated_legendre_function_sequence(m, n, cos_theta, normalized=True)

    # for all orders -m..m and degrees 0..n
    P_values = np.concatenate([P_values[1:][::-1], P_values])
    P_derivs = np.concatenate([P_derivs[1:][::-1], P_derivs])
    dP_dtheta = -sin_theta * P_derivs.clip(None, 1e14) # prevent 0 * Inf = NaN
    assert dP_dtheta.shape == (2*m+1, n+1, *theta.shape)
    assert P_values.shape == (2*m+1, n+1, *theta.shape)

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
    power_norm = spherical_power_norm( np.arange(-m, m + 1), np.arange(0, n + 1) )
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
    E_theta, E_phi : array-like, shape (N_points,)
        Tangential field components at N points.
    r, theta, phi : array-like, shape (N_points,)
        Coordinates of the N points.
    wavelength : float
        Wavelength for the radial functions.
    c : int
        Type of radial function.
    max_n : int
        Maximum nth degree to include.
    
    Returns
    -------
    coefficients : numpy structured array
        Structured array with fields:
        - 'm' : int, azimuthal quantum number
        - 'n' : int, principal quantum number  
        - 'coef_a' : complex, coefficient value
        - 'coef_b' : complex, coefficient value
    """
    E_theta = np.asarray(E_theta, dtype=complex)
    E_phi   = np.asarray(E_phi, dtype=complex)
    r       = np.asarray(r)
    theta   = np.asarray(theta)
    phi     = np.asarray(phi)

    assert E_theta.shape == E_phi.shape == r.shape == theta.shape == phi.shape,\
        f"{E_theta.shape} != {E_phi.shape} != {r.shape} != {theta.shape} != {phi.shape}"

    # Define dtype for structured array
    dtype = np.dtype([
        ('m', np.int32),
        ('n', np.int32),
        ('coef_a', np.complex128),
        ('coef_b', np.complex128),
    ])

    M, N = spherical_vector_wave_equation(
        wavelength=wavelength, c=c, max_n=max_n, r=r, theta=theta, phi=phi
    )

    weights = np.sin(theta) # try to solve high value at poles

    # Calculate total number of num_coefficients
    num_coefficients = sum(n + n + 1 for n in range(1, max_n + 1))
    coefficients = np.zeros(num_coefficients, dtype=dtype)

    idx = 0
    for n in range(1, max_n + 1):
        for m in range(-n, n + 1):

            midx = m + max_n

            m_theta = M[1][midx][n]
            m_phi   = M[2][midx][n]

            n_theta = N[1][midx][n]
            n_phi   = N[2][midx][n]
            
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

            coefficients[idx] = (m, n, coef_a, coef_b)
            idx += 1
    
    return coefficients

def spherical_vector_wave_reconstruct(coefficients, r, theta, phi, wavelength, c):
    """
    Reconstruct field from spherical coefficients.
    
    Parameters
    ----------
    coefficients : numpy structured array
        From spherical_scalar_wave_coefficients.
    r, theta, phi : array-like, shape (N_points,)
        Coordinates of the N points.
    wavelength : float
        Wavelength for the radial functions.
    c : int
        Type of radial function.
    max_n : int
        Maximum nth degree to include.
    
    Returns
    -------
    reconstructed_field : array-like
        Vector field reconstructed from the coefficients (r, theta, phi).
    """
    r     = np.asarray(r)
    theta = np.asarray(theta)
    phi   = np.asarray(phi)

    assert r.shape == theta.shape == phi.shape

    max_n = np.max(coefficients["n"])

    assert max_n > 0
    
    M, N = spherical_vector_wave_equation(
        wavelength=wavelength, c=c, max_n=max_n, r=r, theta=theta, phi=phi
    )

    shape = (3, *r.shape)
    reconstructed = np.zeros(shape, dtype=complex)
    
    for m, n, a, b in coefficients:
        if np.abs(a) > 1e-14 or np.abs(b) > 1e-14: # Skip negligible coefficients
            midx = m + max_n
            reconstructed[0] += a * M[0][midx][n] + b * N[0][midx][n]
            reconstructed[1] += a * M[1][midx][n] + b * N[1][midx][n]
            reconstructed[2] += a * M[2][midx][n] + b * N[2][midx][n]
    
    return reconstructed