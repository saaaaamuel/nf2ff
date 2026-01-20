import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np
import time
import nf2ff

# use synthetic test field
phi = np.linspace(0 * np.pi, 2 * np.pi, 360 // 4)
theta = np.linspace(0 * np.pi, 1 * np.pi, 180 // 4)
phi, theta = np.meshgrid(phi, theta, indexing='ij')

print("solving...")

wavelength = 1.0
max_n = 20
c = 1
r = np.full_like(theta, 10)
scalar = True

start = time.time()

# select test field
match 1:
    case 0: power = np.sin(theta) * np.exp(1j * 2 * np.pi * phi)
    case 1: power = np.sin(phi) * np.exp(1j * 2 * np.pi * np.sin(phi) * np.cos(theta))
    case 2: power = (np.sin(2*phi) * np.sin(2*theta) + 1) * np.exp(1j * 3 * np.pi * np.sin(theta) * np.cos(phi))
    case _: power = (np.sin(2*theta) * np.cos(phi)**2 + 0.3 * np.sin(5*theta) * np.sin(2*phi)) * np.exp(1j * 3 * np.pi * np.sin(theta) * np.cos(phi - np.pi/4))

if scalar:
    coeffs = nf2ff.spherical_scalar_wave_coefficients(
        field_data=power,
        r=r,
        theta=theta,
        phi=phi,
        wavelength=wavelength,
        c=c,
        max_n=max_n,
    )
else:
    E_theta = np.zeros_like(theta, dtype=complex)
    E_phi = power

    coeffs = nf2ff.spherical_vector_wave_coefficients(
        E_theta = E_theta,
        E_phi = E_phi,
        r=r,
        theta=theta,
        phi=phi,
        wavelength=wavelength,
        c=c,
        max_n=max_n,
    )

print("time elapsed:", time.time() - start, "seconds")

print("reconstructing...")

start = time.time()

if scalar:
    recon = nf2ff.spherical_scalar_wave_reconstruct(
        coefficients=coeffs,
        r=r,
        theta=theta,
        phi=phi,
        wavelength=wavelength,
        c=c,
    )
else:
    recon = nf2ff.spherical_vector_wave_reconstruct(
        coefficients=coeffs,
        r=r,
        theta=theta,
        phi=phi,
        wavelength=wavelength,
        c=c,
    )
    recon = np.linalg.norm(recon, axis=0) # get magnitude
    # recon = recon[2] # get phi component

print("time elapsed:", time.time() - start, "seconds")

print("plotting...")
plt.close()

def spherical_to_cartesian(r, theta, phi):
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)
    return x, y, z

x, y, z = spherical_to_cartesian(r, theta, phi)

phi_deg = np.degrees(phi[:, 0])
theta_deg = np.degrees(theta[0, :])
idx_phi180 = np.argmin(np.abs(phi_deg - 180))
idx_theta90 = np.argmin(np.abs(theta_deg - 90))

abs_power = np.abs(power)
abs_recon = np.abs(recon)
vmax = abs_power.max()
norm = plt.Normalize(vmin=0, vmax=vmax)
colors_power = cm.viridis(norm(abs_power))
colors_recon = cm.viridis(norm(abs_recon))

fig = plt.figure(figsize=(8, 8))
gs = plt.GridSpec(2, 2, figure=fig)

ax = fig.add_subplot(gs[0, 0])
ax.set_title("Original 2D")
ax.set_xlabel("Theta")
ax.set_ylabel("Phi")
ax.imshow(colors_power, cmap="viridis")

ax = fig.add_subplot(gs[0, 1])
ax.set_title("Reconstructed 2D")
ax.set_xlabel("Theta")
ax.set_ylabel("Phi")
ax.imshow(colors_recon, cmap="viridis")

ax = fig.add_subplot(gs[1, 0])
ax.set_title("Theta 90°")
ax.set_xlabel("Phi")
ax.set_ylabel("Power")
ax.set_ylim(0, 2)
ax.plot(phi_deg, abs_power[:, idx_theta90], label="original")
ax.plot(phi_deg, abs_recon[:, idx_theta90], '--', label="reconstructed")
ax.legend()

ax = fig.add_subplot(gs[1, 1])
ax.set_title("Phi 180°")
ax.set_xlabel("Theta")
ax.set_ylabel("Power")
ax.set_ylim(0, 2)
ax.plot(theta_deg, abs_power[idx_phi180, :], label="original")
ax.plot(theta_deg, abs_recon[idx_phi180, :], '--', label="reconstructed")
ax.legend()

plt.tight_layout(h_pad=2)
plt.show()