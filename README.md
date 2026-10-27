# ShakerTable
Shaker table project for ENGR-496

## Linear-motor vibration study

Open **[linearMotor.ipynb](linearMotor.ipynb)** and run all cells. The study evaluates
Tecnotion UF3 + UF72 for **0–10 Hz at 1 kg total moving mass**, with editable motor,
track, drive and specimen parameters. UF3 is the coil; UF72 is the magnet track.
No displacement/acceleration amplitude has been specified, so results show the
feasible operating envelope rather than an unconditional requirement pass.

The notebook includes harmonic motion, modal analysis, motor reaction forces,
synthetic earthquake replay, response spectra, force saturation, thermal/drive
screens, parameter sensitivity, and three animation players. Inputs and engineering
assumptions are explained alongside the calculations. A measured earthquake CSV
can replace the synthetic example (`time_s,acceleration`, explicit units).

- [Presentation report](outputs/linear_motor/linear_motor_report.html): saved graphs,
  explanations and embedded animation players. Open locally in a browser.
- [Resonance animation](outputs/linear_motor/resonance_animation.html)
- [Harmonics animation](outputs/linear_motor/harmonics_animation.html)
- [Earthquake animation](outputs/linear_motor/earthquake_animation.html)
- [Generated conclusions](outputs/linear_motor/engineering_summary.md)
- [Physics implementation](shaker_physics.py)

Install notebook dependencies, if needed:

```powershell
py -3.13 -m pip install -r requirements-linear-motor.txt
```

Run the physical validation tests:

```powershell
py -3.13 -m unittest discover -s tests -v
```

Rebuild and execute the notebook and its HTML report:

```powershell
py -3.13 scripts/build_linear_motor_notebook.py --execute
```

The build script regenerates notebook cells; copy notebook edits into the builder
before rebuilding. Ordinary **Run All** preserves edits and regenerates figures,
animations, CSV data and summary files. To export an edited notebook directly:

```powershell
py -3.13 scripts/export_linear_motor_report.py
```

The comparison assumes a horizontal axis and uses preliminary travel, guide-loss,
specimen and controller parameters. The notebook cites the motor specifications
and distinguishes assumptions from published ratings. Original mechanism notebooks
and their existing outputs are separate from this study.
