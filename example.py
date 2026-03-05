import numpy as np
import time
import nf2ff
from plotly.subplots import make_subplots
import plotly.graph_objects as go

max_n = 20
c = 4

wavelength = 0.003
nf_r = 5 * wavelength
ff_r = 1000 * wavelength

nf_dataset = "data\Horn_5lmd.csv"

print("loading csv...")

nf_data = np.genfromtxt(nf_dataset, delimiter=',', names=True)

nf_phi = np.deg2rad(nf_data["Phideg"])
nf_theta = np.deg2rad(nf_data["Thetadeg"])
nf_E_phi = nf_data["reNearEPhiV_per_meter"] + 1j * nf_data["imNearEPhiV_per_meter"]
nf_E_theta =  nf_data["reNearEThetaV_per_meter"] + 1j * nf_data["imNearEThetaV_per_meter"]

ff_phi = np.deg2rad(nf_data["Phideg"])
ff_theta = np.deg2rad(nf_data["Thetadeg"])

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

def get_3d_data(E):
    E = E.flatten() / np.max(np.abs(E))
    theta = np.linspace(0, np.pi, 181)
    phi = np.linspace(0, 2 * np.pi, 361)
    theta = theta.reshape(181, 1)
    phi = phi.reshape(1, 361)

    level_db = -40
    for i in range(len(E)):
        if E[i] < 10**(level_db/20):
            E[i] = 0
        else:
            E[i] = 20*np.log10(E[i])-level_db
    E = E.reshape(181, 361)

    X = E * np.sin(theta) * np.cos(phi)
    Y = E * np.sin(theta) * np.sin(phi)
    Z = E * np.cos(theta) * np.ones_like(phi)

    return X, Y, Z, E

ff_recon_mag = np.sqrt(np.abs(ff_recon_phi)**2 + np.abs(ff_recon_theta)**2)
X, Y, Z, E = get_3d_data(ff_recon_mag)

fig = make_subplots(rows=1, cols=1, specs=[[{"is_3d": True}]])
fig.add_trace(go.Surface(x=X, y=Y, z=Z, surfacecolor=E))
fig.show()