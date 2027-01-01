# Figures 4–20

Use the fitted observations and response arrays stored in the plots archive. From the repository subdirectory containing the main README, run the following commands in a new 64-bit Python environment.

```sh
python reproduce.py --figures --keep drawings --extract-only
cd drawings/figures
python -m pip install -r Reproduction/requirements.txt
python Fig13/draw13.py
python Reproduction/reproduce.py output
```

The complete export uses Windows, OriginPro and the Euclid font family. The repository supplies the scripts and numerical inputs. Origin creates a new project for each graph. To plot a subset, append the figure numbers, for example `python Reproduction/reproduce.py selected 9 14 16`. Use a new destination for each export. On a machine with Euclid and without Origin, `python Reproduction/reproduce.py comparison --engine python` draws the two-dimensional plots for Figs. 4–8, 10–12 and 14–20.

Figure 9 uses Origin for the first three plots and stores the fourth as a rotatable surface. The script `mesh9.py` projects the surface onto the publication page. The entries of `Fig09_surface.csv` are mean reductions in absolute component error over 522 histories. The 64 rows represent LF intervals. Adjacent rows share an endpoint. A positive entry means that LF + NN had the smaller mean absolute error.

Figure 13 uses the stored spatial basis vectors and structural geometry. Its script writes PDF, SVG and PNG files in the Fig13 directory. Use the environment variable `EUCLID_DIR` if the fonts are stored outside the standard Windows font directory.
