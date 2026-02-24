# nf2ff

A Python package for Near-field to Far-field Transformation Algorithm for Antenna Measurement System.

## Features
This package only implements near-field to far-field transformation in spherical coordinates, supporting both scalar and vector forms.

## How to use
- see [example](example.py)
- This package uses r for radial distance, theta for polar angle, and phi for azimuthal angle.
Beware: do not switch theta and phi!

## Python package's dependencies
- [NumPy](https://numpy.org/) 1.26.4
- [SciPy](https://scipy.org/) 1.14.1

## References

```bibtex
@book{hansen1988spherical,
  title={Spherical Near-field Antenna Measurements},
  author={Hansen, J.E. and Institution of Electrical Engineers},
  isbn={9780863411106},
  lccn={88182188},
  series={IEE electromagnetic waves series},
  url={https://books.google.com.hk/books?id=x1IFmCaymNQC},
  year={1988},
  publisher={P. Peregrinus}
}
```