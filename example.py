import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np
import time
import nf2ff

max_n = 10
c = 4

wavelength = 0.003
nf_r = 5 * wavelength
ff_r = 1000 * wavelength

nf_dataset = "data\Patch_5lmd.csv"
ff_dataset = "data\Patch_1000lmd.csv"

print("loading csv...")

nf_data = np.genfromtxt(nf_dataset, delimiter=',', names=True)
ff_data = np.genfromtxt(ff_dataset, delimiter=',', names=True)

nf_phi = np.deg2rad(nf_data["Phideg"])
nf_theta = np.deg2rad(nf_data["Thetadeg"])
nf_E_phi = nf_data["reNearEPhiV_per_meter"] + 1j * nf_data["imNearEPhiV_per_meter"]
nf_E_theta =  nf_data["reNearEThetaV_per_meter"] + 1j * nf_data["imNearEThetaV_per_meter"]

ff_phi = np.deg2rad(ff_data["Phideg"])
ff_theta = np.deg2rad(ff_data["Thetadeg"])
ff_E_phi = ff_data["reNearEPhiV_per_meter"] + 1j * ff_data["imNearEPhiV_per_meter"]
ff_E_theta =  ff_data["reNearEThetaV_per_meter"] + 1j * ff_data["imNearEThetaV_per_meter"]

print("solving near field...")
start = time.time()

coeffs = nf2ff.spherical_vector_wave_coefficients(
    E_theta = nf_E_theta,
    E_phi = nf_E_phi,
    r=nf_r,
    theta=nf_theta,
    phi=nf_phi,
    wavelength=wavelength,
    c=c,
    max_n=max_n,
)

print("time elapsed:", time.time() - start, "seconds")

print("reconstructing far field...")
start = time.time()

ff_recon_r, ff_recon_theta, ff_recon_phi = nf2ff.spherical_vector_wave_reconstruct(
    coefficients=coeffs,
    r=ff_r,
    theta=ff_theta,
    phi=ff_phi,
    wavelength=wavelength,
    c=c,
)

print("time elapsed:", time.time() - start, "seconds")

print("plotting...")
plt.close()

grid = (181,361)

def spherical_to_cartesian(r, theta, phi):
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)
    return x, y, z

ff_E_mag = np.abs(ff_E_phi)**2 + np.abs(ff_E_theta)**2
ff_E_mag_2d = ff_E_mag.reshape(grid)

ff_recon_mag = np.abs(ff_recon_phi)**2 + np.abs(ff_recon_theta)**2
ff_recon_mag_2d = ff_recon_mag.reshape(grid)

ff_theta_2d, ff_phi_2d, = ff_theta.reshape(grid), ff_phi.reshape(grid)

vmax = np.max(ff_E_mag_2d)
norm = plt.Normalize(vmin=0, vmax=vmax)

error = np.abs(ff_recon_mag_2d - ff_E_mag_2d)
error_mean = np.mean(error)
error_max = np.max(error)

print(f"error mean : {error_mean} {error_mean/vmax*100}%")
print(f"error max  : {error_max} {error_max/vmax*100}%")

fig = plt.figure(figsize=(8, 8))
gs = plt.GridSpec(2, 2, figure=fig)

ax = fig.add_subplot(gs[0, 0], projection='3d')
ax.set_title("Original Far Field 3D")
X, Y, Z, = spherical_to_cartesian(ff_E_mag_2d, ff_theta_2d, ff_phi_2d)
ax.plot_surface(
    X, Y, Z,
    facecolors=cm.viridis(norm(ff_E_mag_2d)),
    shade=False,
)
ax.set_box_aspect([1,1,1])
ax.view_init(elev=20, azim=35)

ax = fig.add_subplot(gs[0, 1], projection='3d')
ax.set_title("Reconstructed Far Field 3D")
X, Y, Z, = spherical_to_cartesian(ff_recon_mag_2d, ff_theta_2d, ff_phi_2d)
ax.plot_surface(
    X, Y, Z,
    facecolors=cm.viridis(norm(ff_recon_mag_2d)),
    shade=False,
)
ax.set_box_aspect([1,1,1])
ax.view_init(elev=20, azim=35)

ax = fig.add_subplot(gs[1, 0])
ax.set_title("Original Far Field 2D")
im = ax.imshow(norm(ff_E_mag_2d), cmap='viridis')

ax = fig.add_subplot(gs[1, 1])
ax.set_title("Error")
im = ax.imshow(error, cmap='viridis')

plt.show()