"""Rebuild the notebook source; --execute also saves outputs and an offline report.

Run from the repository: py -3.13 scripts/build_linear_motor_notebook.py --execute
Do not rebuild after editing the notebook unless its edits were copied here.
"""
from pathlib import Path
import argparse
import textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(textwrap.dedent(text).strip()))


md(r"""
# Linear-motor vibration table
## An engineering investigation of 0–10 Hz motion at 1 kg total moving mass

**ENGR-496 · UF3 coil + UF72 magnet track · harmonic and earthquake excitation**

This notebook answers **how much motion is available at each frequency**, how an elastic
specimen changes motor demand, and how to screen another linear motor using its own specifications.
Amplitude has not been specified, so the result is an operating envelope rather than an unconditional pass/fail.

**The 1 kg budget includes everything that moves:** coil, carriage, fixture, moving cable contribution,
and specimen. The flexible example allocates 0.6 kg to three specimen masses and 0.4 kg to the platform assembly.
The fixed magnet track is excluded. UF72 is a magnet yoke, not a second motor.

**Run:** select a Python kernel, then **Run All**. Edit the configuration cell below and rerun.
An optional live explorer appears near the end. Graphs and offline animation players are saved under
`outputs/linear_motor/`; `linear_motor_report.html` is the shareable report after the build script runs.
Animations have play/pause, a time slider, and slow playback for visible 10 Hz motion.

**Presentation route:** requirements → ratings and travel → rigid envelope → resonant modes → harmonics
→ earthquake replay → motor utilization → conclusions. Technical equations and validation are included.
""")

code(r"""
from pathlib import Path
from dataclasses import asdict, replace
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import HTML, Markdown, display
from shaker_physics import *

OUT = Path('outputs/linear_motor')
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    'figure.figsize': (11.5, 5.5), 'figure.dpi': 110, 'savefig.dpi': 220,
    'font.size': 11, 'axes.titlesize': 13, 'axes.labelsize': 11,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': .18,
    'axes.prop_cycle': plt.cycler(color=['#136e82','#d5772e','#8255a2','#488e4b','#365d98']),
    'figure.constrained_layout.use': True,
})

def save_figure(fig, name):
    fig.savefig(OUT / (name + '.png'), bbox_inches='tight')
    fig.savefig(OUT / (name + '.svg'), bbox_inches='tight')
    plt.show()
    plt.close(fig)

def show_player(response, title, subtitle, filename, motor, stage):
    doc = animation_document(response, title, subtitle,
                             limits(motor,stage)['peak_force_N'], stroke(motor,stage))
    (OUT / filename).write_text(doc, encoding='utf-8')
    display(HTML(embedded_player(doc)))

def table(frame, digits=3):
    display(frame.style.format(precision=digits))
""")

md(r"""
### 1 · Editable inputs and provenance

Manufacturer values: [Tecnotion UF product page](https://www.tecnotion.com/products/ironless-motors-uf-series/)
and [ironless brochure v1.4, printed pp. 14–15](https://www.tecnotion.com/wp-content/uploads/2025/11/Ironless_brochure_English_v1.4.pdf).
Checked **October 27, 2026**. Ratings have ±10% catalog tolerance. Continuous ratings assume a 20°C
mounting surface and the specified coil temperature; speed depends on the drive and bus voltage.
The notebook applies a 0.90 force factor as an illustrative allowance for force-rating uncertainty.
This is not a tolerance stack for every parameter.

The default **19 mm total stroke (±9.5 mm)** is a conservative geometric assumption:
72 mm track − 49 mm coil − two 2 mm clearances. It is **not a manufacturer-certified usable stroke**.
Set `verified_stroke_m` when assembly/CAD measurements establish actual full-force travel.

To evaluate another motor, copy `asdict(UF3)` into `CUSTOM_MOTOR_SPECS`, replace its values with the
candidate's data, supply its stage/drive settings, and select `ACTIVE_MOTOR = 'custom'`.
Do not leave UF3 electrical or thermal values in place for a different motor. SI units are used throughout;
current is phase RMS equivalent, voltage is line-to-line peak, and amplitudes are **one-sided**.
""")

code(r"""
# ---- CHANGE THESE INPUTS, THEN RUN ALL ----
UF3 = Motor()
UF6 = replace(UF3, name='Tecnotion UF6', continuous_force_N=39., peak_force_N=85.,
              continuous_current_Arms=3.17, peak_current_Arms=6.9,
              resistance_phase_ohm_25C=1.8, inductance_phase_H=.00062,
              coil_length_m=.097, coil_mass_kg=.087, thermal_resistance_K_W=1.2)

CUSTOM_MOTOR_SPECS = None
# Example workflow (replace ALL values using the new datasheet):
# CUSTOM_MOTOR_SPECS = asdict(UF3)
# CUSTOM_MOTOR_SPECS.update(name='Candidate', continuous_force_N=..., peak_force_N=..., ...)
ACTIVE_MOTOR = 'UF3'  # 'UF3', 'UF6', or 'custom'

STAGE = Stage(
    total_mass_kg=1.0,             # ALL moving mass; do not add the coil again
    track_length_m=.072,          # UF72; use .120 for a UF120 track
    end_clearance_m=.002,         # per end; geometric assumption
    verified_stroke_m=None,       # set measured total stroke here, e.g. .018
    guide_damping_Ns_m=2.0,       # assumed viscous guide/cable loss, horizontal axis
    guide_stiffness_N_m=0.0,      # no return spring in the default assembly
    force_derating=.90,
    bus_voltage_V=60.0, voltage_utilization=.90,
    drive_peak_current_Arms=3.5, drive_continuous_current_Arms=1.58,
    mount_temperature_C=20.0,
)

# Illustrative specimen, NOT measured properties of the proposed hardware.
SPECIMEN = Structure(masses_kg=(.2,.2,.2), story_stiffness_N_m=(159.46,)*3,
                     damping_ratios=(.03,)*3)
EXAMPLE_AMPLITUDE_M = .005         # illustration only; NOT a design requirement
HARMONICS = [(1.5,.003,0.), (4.5,.0006,.5), (7.5,.00025,1.)]
EARTHQUAKE_CSV = None             # e.g. Path('my_record.csv'); columns below
EARTHQUAKE_UNITS = 'g'            # 'g', 'm/s2', or 'cm/s2'
EARTHQUAKE_PGA_G = .35            # synthetic demonstration only
EARTHQUAKE_SEED = 496
DT_S = .002                       # 500 samples/s; independent of animation playback
REPLAY_UTILIZATION = .85          # headroom after force derating

MOTORS = {'UF3': UF3, 'UF6': UF6}
if CUSTOM_MOTOR_SPECS is not None:
    missing = set(asdict(UF3)) - set(CUSTOM_MOTOR_SPECS)
    if missing:
        raise ValueError(f'Custom motor needs explicit entries for: {sorted(missing)}')
    MOTORS['custom'] = Motor(**CUSTOM_MOTOR_SPECS)
MOTOR = MOTORS[ACTIVE_MOTOR]
# UF6 needs a longer track and a correspondingly rated drive; no silent changes.
LIM = limits(MOTOR, STAGE)
validate_mass(STAGE, SPECIMEN)
if STAGE.total_mass_kg-sum(SPECIMEN.masses_kg) < MOTOR.coil_mass_kg:
    raise ValueError('Platform mass allowance must include at least the motor coil.')
PARAMETERS = {'motor':asdict(MOTOR), 'stage':asdict(STAGE), 'specimen':asdict(SPECIMEN),
              'harmonics':HARMONICS,'dt_s':DT_S,'earthquake_csv':str(EARTHQUAKE_CSV),
              'earthquake_units':EARTHQUAKE_UNITS,'synthetic_pga_g':EARTHQUAKE_PGA_G,
              'seed':EARTHQUAKE_SEED,'replay_utilization':REPLAY_UTILIZATION}
(OUT/'parameters.json').write_text(json.dumps(PARAMETERS,indent=2),encoding='utf-8')
table(pd.DataFrame({
    'Quantity':['Total moving mass [kg]','Specimen mass [kg]','Platform + coil allowance [kg]',
                'Assumed usable total stroke [mm]','Screen peak force [N]',
                'Screen continuous force [N]','Speed rating [m/s]','Estimated available Vll peak [V]'],
    'Value':[STAGE.total_mass_kg,sum(SPECIMEN.masses_kg),STAGE.total_mass_kg-sum(SPECIMEN.masses_kg),
             LIM['stroke_m']*1000,LIM['peak_force_N'],LIM['continuous_force_N'],
             LIM['speed_m_s'],LIM['voltage_V']]}))
""")

md(r"""
### 2 · What “0–10 Hz capability” means

For a sinusoid, $x=A\sin(2\pi ft)$, $v_{pk}=2\pi fA$ and $a_{pk}=(2\pi f)^2A$.
The horizontal rigid-body force is $F=m\ddot x+c_g\dot x+k_gx$;
its complex impedance is $Z=k_g-m\omega^2+i\omega c_g$.

$$A_{max}(f)=\min\left[\frac{S}{2},\frac{v_{max}}{\omega},
\frac{F_{pk}}{|Z|},\frac{\sqrt{2}F_{cont}}{|Z|}, A_{voltage}\right].$$

Continuous force is compared with **time RMS force**, so a sustained sinusoid may have a peak above
the continuous rating. Peak force still applies at every instant. The thermal model checks waveform heating separately.
At **0 Hz**, there is no oscillation or nonzero sinusoidal acceleration: the table can hold a static offset;
the static force limit uses $F_{cont}$ without the $\sqrt2$ multiplier. For a fixed acceleration target,
required travel diverges as $f\to0$.

These are **prescribed-motion sizing screens**, conditional on stable tracking by a suitable controller.
They include neither measured servo bandwidth nor structural resonances of the frame/guide assembly.
""")

code(r"""
FREQ = np.r_[0., np.linspace(.05,10,800)]
rigid = harmonic_envelope(FREQ,MOTOR,STAGE)
fig,axs = plt.subplots(2,2,figsize=(12,8))
ax=axs[0,0]
for name,curve in rigid['components'].items():
    ax.plot(FREQ,curve*1000,label=name.replace('_',' '),lw=1.3)
ax.plot(FREQ,rigid['amplitude_m']*1000,color='#102740',lw=3,label='usable envelope')
ax.fill_between(FREQ,0,rigid['amplitude_m']*1000,color='#136e82',alpha=.12)
ax.axhline(EXAMPLE_AMPLITUDE_M*1000,color='#9b3b35',ls='--',label='illustrative target')
ax.set(xlim=(0,10),ylim=(0,LIM['stroke_m']*700),xlabel='Frequency [Hz]',ylabel='One-sided amplitude [mm]',title='Each limit versus frequency')
ax.legend(fontsize=8,ncol=2)
axs[0,1].plot(FREQ,rigid['acceleration_m_s2']/G,lw=2.5,label='available peak acceleration')
for target in [.1,.5,1.]:
    axs[0,1].axhline(target,ls=':',lw=1,label=f'{target:g} g reference')
axs[0,1].set(xlabel='Frequency [Hz]',ylabel='Peak acceleration [g]',title='Acceleration envelope',xlim=(0,10))
axs[0,1].legend(fontsize=9)
for amp_mm in [1,3,5,9.5]:
    axs[1,0].plot(FREQ,abs(rigid['impedance_N_m'])*amp_mm/1000,label=f'±{amp_mm:g} mm')
axs[1,0].axhline(LIM['peak_force_N'],color='#b74134',ls='--',label='peak limit')
axs[1,0].axhline(np.sqrt(2)*LIM['continuous_force_N'],color='#102740',ls=':',label='continuous sine peak')
axs[1,0].set(xlabel='Frequency [Hz]',ylabel='Required peak force [N]',title='Amplitude costs force quadratically in frequency',xlim=(0,10))
axs[1,0].legend(fontsize=8,ncol=2)
fp=FREQ[1:]
for target in [.1,.5,1.]:
    axs[1,1].semilogy(fp,target*G/(2*np.pi*fp)**2*1000,label=f'{target:g} g target')
axs[1,1].semilogy(fp,rigid['amplitude_m'][1:]*1000,color='#102740',lw=2.5,label='available amplitude')
axs[1,1].set(xlabel='Frequency [Hz]',ylabel='Required one-sided amplitude [mm]',ylim=(.1,1e4),title='Low-frequency acceleration needs long travel',xlim=(0,10))
axs[1,1].legend(fontsize=9)
fig.suptitle(f'{MOTOR.name} | {STAGE.total_mass_kg:g} kg total | rigid payload',fontsize=17)
save_figure(fig,'01_rigid_capability')

sample_f=np.array([0,.5,1,2,5,8,10])
sample=harmonic_envelope(sample_f,MOTOR,STAGE)
capability=pd.DataFrame({'Frequency [Hz]':sample_f,'Amplitude ± [mm]':sample['amplitude_m']*1000,
                        'Total stroke [mm]':sample['amplitude_m']*2000,
                        'Peak accel [g]':sample['acceleration_m_s2']/G,'Active limit':sample['limiting']})
table(capability)
capability.to_csv(OUT/'rigid_capability.csv',index=False)
""")

md(r"""
### 3 · Motor/track alternatives and mass sensitivity

Longer track increases travel but does not increase a coil's force. A larger coil increases force but occupies
more track length and needs a larger drive. The comparison below gives each assembly its stated track and
matching current capacity while holding **total moving mass at the selected value**. That isolates motor effects;
a real redesign must close its own mass budget. The custom motor appears when configured.
""")

code(r"""
assemblies = {
    'UF3 + UF72': (UF3,replace(STAGE,track_length_m=.072,verified_stroke_m=None,
                             drive_peak_current_Arms=3.5,drive_continuous_current_Arms=1.58)),
    'UF3 + UF120': (UF3,replace(STAGE,track_length_m=.120,verified_stroke_m=None,
                              drive_peak_current_Arms=3.5,drive_continuous_current_Arms=1.58)),
    'UF6 + UF120': (UF6,replace(STAGE,track_length_m=.120,verified_stroke_m=None,
                              drive_peak_current_Arms=6.9,drive_continuous_current_Arms=3.17)),
}
if 'custom' in MOTORS:
    assemblies['custom assembly']=(MOTORS['custom'],STAGE)
fig,axs=plt.subplots(1,2,figsize=(12,5))
comparison=[]
for name,(motor,stage) in assemblies.items():
    e=harmonic_envelope(FREQ,motor,stage)
    axs[0].plot(FREQ,e['amplitude_m']*1000,label=name,lw=2)
    comparison.append({'Assembly':name,'Assumed stroke [mm]':stroke(motor,stage)*1000,
                       '10 Hz amplitude ± [mm]':e['amplitude_m'][-1]*1000,
                       '10 Hz peak accel [g]':e['acceleration_m_s2'][-1]/G})
axs[0].set(xlabel='Frequency [Hz]',ylabel='One-sided amplitude [mm]',title='Assembly comparison',xlim=(0,10))
axs[0].legend(fontsize=9)
masses=np.linspace(.7,3,80); fs=np.linspace(.1,10,200)
mass_map=np.array([harmonic_envelope(fs,MOTOR,replace(STAGE,total_mass_kg=m))['amplitude_m'] for m in masses])*1000
im=axs[1].pcolormesh(fs,masses,mass_map,cmap='viridis',shading='auto')
if mass_map.min()<EXAMPLE_AMPLITUDE_M*1000<mass_map.max():
    cs=axs[1].contour(fs,masses,mass_map,levels=[EXAMPLE_AMPLITUDE_M*1000],colors='white')
    axs[1].clabel(cs,fmt=lambda v:f'±{v:g} mm example',fontsize=8)
axs[1].axhline(STAGE.total_mass_kg,color='#dd733b',ls='--')
axs[1].set(xlabel='Frequency [Hz]',ylabel='Total moving mass [kg]',title='Rigid amplitude envelope versus mass')
fig.colorbar(im,ax=axs[1],label='One-sided amplitude [mm]')
save_figure(fig,'02_motor_and_mass_comparison')
table(pd.DataFrame(comparison))
""")

md(r"""
### 4 · Resonant modes and the reaction force seen by the motor

The specimen is a linear three-story shear model. Relative floor coordinates $u$ obey
$$M\ddot u+C\dot u+Ku=-M\mathbf1\ddot x_b.$$
Story stiffnesses connect adjacent masses; the bottom spring connects to the table. Eigenvectors solve
$K\phi_j=\omega_j^2M\phi_j$ and are mass normalized. Modal damping forms $C$ from the specified
modal damping ratios. This model stays elastic; it does not predict yielding, rocking, or fixture slip.

The motor must accelerate the platform **and the moving specimen**:
$$F_m=m_{total}\ddot x_b+\mathbf1^TM\ddot u+c_g\dot x_b+k_gx_b.$$
This prevents counting the specimen twice. At resonance the specimen reaction can greatly exceed the
rigid-payload estimate. Modes are properties of the **specimen**, while harmonics are frequency components
of the **excitation**. Exciting a harmonic near a mode couples the two effects.
Above specimen resonances, partial dynamic isolation can reduce the effective moving mass and motor demand.
Thus flexibility can raise or lower the amplitude envelope; a larger table allowance does not imply small specimen deformation.
""")

code(r"""
MODES=modal_properties(SPECIMEN)
modal_table=pd.DataFrame({'Mode':np.arange(1,len(SPECIMEN.masses_kg)+1),
                         'Frequency [Hz]':MODES['frequency_Hz'],
                         'Damping [%]':100*np.array(SPECIMEN.damping_ratios),
                         'Effective mass [kg]':MODES['effective_mass_kg'],
                         'Effective mass [% of specimen]':100*MODES['effective_mass_fraction']})
table(modal_table)
modal_table.to_csv(OUT/'modal_properties.csv',index=False)
fig,axs=plt.subplots(1,3,figsize=(12,4.7),sharey=True)
for j,ax in enumerate(axs):
    shape=MODES['phi'][:,j]/np.max(abs(MODES['phi'][:,j]))
    ax.axvline(0,color='#aab7c5',ls='--',lw=1)
    ax.plot(np.r_[0,shape],np.arange(4),'o-',lw=3)
    ax.set(xlim=(-1.25,1.25),yticks=range(4),xlabel='Normalized relative displacement',
           title=f'Mode {j+1}: {MODES["frequency_Hz"][j]:.2f} Hz')
axs[0].set_ylabel('Floor (0 = table)')
save_figure(fig,'03_mode_shapes')

flex=harmonic_envelope(FREQ,MOTOR,STAGE,SPECIMEN)
fig,axs=plt.subplots(1,3,figsize=(14,4.8))
for j in range(3):
    axs[0].semilogy(FREQ,abs(1+flex['relative_transfer'][:,j]),label=f'Floor {j+1}')
axs[0].set(xlabel='Frequency [Hz]',ylabel='Absolute floor / table amplitude',title='Motion amplification',xlim=(0,10))
axs[0].legend(fontsize=9)
axs[1].plot(FREQ,abs(rigid['impedance_N_m'])/1000,label='Rigid payload')
axs[1].plot(FREQ,abs(flex['impedance_N_m'])/1000,label='Flexible specimen')
axs[1].set(xlabel='Frequency [Hz]',ylabel='Required peak force per mm [N/mm]',title='Specimen reaction changes demand',xlim=(0,10))
axs[1].legend(fontsize=9)
axs[2].plot(FREQ,rigid['amplitude_m']*1000,label='Rigid payload',lw=2)
axs[2].plot(FREQ,flex['amplitude_m']*1000,label='Flexible specimen',lw=2)
axs[2].set(xlabel='Frequency [Hz]',ylabel='One-sided amplitude [mm]',title='Elastic response changes the envelope',xlim=(0,10))
axs[2].legend(fontsize=9)
for ax in axs:
    for f in MODES['frequency_Hz']:
        ax.axvline(f,color='#9b7d99',ls=':',alpha=.5)
save_figure(fig,'04_resonance_and_force')
""")

md(r"""
### 5 · Visible resonance: the table and the three floors

The player uses a single sinusoid at the first mode. Motion is attenuated to fit the selected motor screens.
It shows the transient build-up from rest relative to the table, followed by resonant motion. The table
motion is prescribed; the force readout is the **required** motor force, not a measured tracking result.
""")

code(r"""
mode_frequency=float(MODES['frequency_Hz'][0])
mode_amp=float(harmonic_envelope([mode_frequency],MOTOR,STAGE,SPECIMEN)['amplitude_m'][0]*.6)
resonance=base_response(harmonic_motion(time_vector(12,DT_S),[(mode_frequency,mode_amp,0)]),STAGE,SPECIMEN)
resonance=scale_response(resonance,replay_scale(resonance,MOTOR,STAGE,REPLAY_UTILIZATION))
show_player(resonance,'Resonance: table and specimen',
            f'First specimen mode: {mode_frequency:.2f} Hz. Prescribed table motion; required motor force.',
            'resonance_animation.html',MOTOR,STAGE)
""")

md(r"""
### 6 · Fundamental and higher harmonics

The default command combines 1.5, 4.5 and 7.5 Hz. Each term has its own amplitude and phase.
Differentiation multiplies displacement amplitude by $\omega$ for velocity and $\omega^2$ for acceleration;
small high-frequency motion can dominate force. Different phases change peak demand while the
individual frequencies stay the same. The **combined waveform** is checked for travel, peak force,
RMS heating and voltage; checking each component independently would miss coincident peaks.

FFT plots use a Hann window and coherent-gain amplitude correction. They show the finite record,
including startup transients in the specimen response. This is commanded harmonic content, not a THD measurement.
""")

code(r"""
harmonic_input=harmonic_motion(time_vector(12,DT_S),HARMONICS)
harmonic=base_response(harmonic_input,STAGE,SPECIMEN)
harmonic_audit=assess(harmonic,MOTOR,STAGE)
fig,axs=plt.subplots(3,2,figsize=(12,10))
for row,(key,unit,mult) in enumerate([('x','Displacement [mm]',1000),('a','Acceleration [g]',1/G),('force','Required force [N]',1)]):
    axs[row,0].plot(harmonic['t'],harmonic[key]*mult,lw=1.4)
    axs[row,0].set(xlim=(0,3),xlabel='Time [s]',ylabel=unit)
    ff,aa=amplitude_spectrum(harmonic['t'],harmonic[key]*mult)
    axs[row,1].plot(ff,aa,lw=1.5)
    axs[row,1].set(xlim=(0,12),xlabel='Frequency [Hz]',ylabel='One-sided amplitude: '+unit)
    for freq,_,_ in HARMONICS: axs[row,1].axvline(freq,color='#d5772e',ls=':',alpha=.5)
axs[0,0].set_title('Time histories (first 3 s)');axs[0,1].set_title('Full-record spectra')
fig.suptitle('Higher harmonics carry disproportionate acceleration and force',fontsize=16)
save_figure(fig,'05_harmonics')
table(pd.DataFrame({'Screen':list(harmonic_audit['ratios']),
                    'Utilization':list(harmonic_audit['ratios'].values())}))
display(Markdown(f'**Combined command:** {"passes" if harmonic_audit["passes"] else "exceeds"} the sizing screens. '
                 f'Largest utilization: **{max(harmonic_audit["ratios"].values()):.2f}** ({harmonic_audit["limiting"]}).'))
show_player(harmonic,'Harmonics: combined table motion',
            'Prescribed multi-sine command and elastic response. Red readout identifies instantaneous travel/force exceedance.',
            'harmonics_animation.html',MOTOR,STAGE)
""")

md(r"""
### 7 · Earthquake input, conditioning and reproducible replay

The default record is **synthetic**, with a fixed seed, amplitude envelope and mixed broadband/narrowband content.
It is not El Centro or another recorded event, and it is not a code design earthquake. It is normalized
to the selected PGA **after** conditioning solely for the demonstration.

For a measured record, set `EARTHQUAKE_CSV` to a CSV with exactly `time_s,acceleration` columns and set
the units explicitly. Time must be uniformly sampled. The importer does not automatically normalize measured PGA.
Preserve the record's event, station, direction, units and original processing notes for a presentation.

Conditioning removes a linear baseline, tapers 15% of the record, and applies a cosine-edged FFT bandpass:
zero below 0.4 Hz and above 10 Hz, transitions 0.4–0.6 Hz and 8–10 Hz. Velocity and displacement are
integrated from the **same spectrum**, so their derivatives agree with the processed acceleration.
Displacement is centered in the travel range. DFT integration assumes periodic continuation; it does not
force the starting/ending velocity to zero. Lead-in/lead-out trajectories must be designed separately for hardware.

Filtering changes PGA, displacement and response spectra. Low-frequency removal is essential to disclose:
this is a **band-limited laboratory replay**, not reproduction of all ground motion.
[USGS processing guidance](https://escweb.wr.usgs.gov/nsmp-data/processing.html) explains why baseline
errors become especially significant after integration.
""")

code(r"""
if EARTHQUAKE_CSV is None:
    earthquake_input,raw_accel=synthetic_earthquake(24.,DT_S,EARTHQUAKE_PGA_G,EARTHQUAKE_SEED)
    record_label='Synthetic demonstration (not an observed earthquake)'
else:
    earthquake_input,raw_accel=load_acceleration_csv(EARTHQUAKE_CSV,EARTHQUAKE_UNITS)
    record_label=f'Conditioned CSV: {Path(EARTHQUAKE_CSV).name}'

earthquake_requested=base_response(earthquake_input,STAGE,SPECIMEN)
requested_audit=assess(earthquake_requested,MOTOR,STAGE)
earthquake_scale=replay_scale(earthquake_requested,MOTOR,STAGE,REPLAY_UTILIZATION)
earthquake=scale_response(earthquake_requested,earthquake_scale)
earthquake_audit=assess(earthquake,MOTOR,STAGE)
display(Markdown(f'**{record_label}.** Processed requested PGA: '
                 f'**{max(abs(earthquake_requested["a"]))/G:.3f} g**. '
                 f'Largest unscaled utilization: **{max(requested_audit["ratios"].values()):.2f}** '
                 f'({requested_audit["limiting"]}). Replay scale: **{earthquake_scale:.3f}×**, '
                 f'giving **{max(abs(earthquake["a"]))/G:.3f} g**. '
                 'Scaling multiplies the complete displacement, velocity, acceleration and linear response; no signal is clipped.'))

fig,axs=plt.subplots(2,2,figsize=(12,8))
t=earthquake['t']
axs[0,0].plot(t,raw_accel/G,color='#a2afbd',lw=.7,label='source (before processing)')
axs[0,0].plot(t,earthquake_requested['a']/G,lw=1,label='processed requested')
axs[0,0].plot(t,earthquake['a']/G,lw=1,label='scaled replay')
axs[0,0].set(xlabel='Time [s]',ylabel='Acceleration [g]',title='Processing and scaling change the input')
axs[0,0].legend(fontsize=8)
for key,label in [('x','Displacement [mm]'),('v','Velocity [mm/s]')]:
    ax=axs[1,0] if key=='x' else axs[1,1]
    ax.plot(t,earthquake_requested[key]*1000,alpha=.5,label='requested')
    ax.plot(t,earthquake[key]*1000,label='scaled replay')
    ax.set(xlabel='Time [s]',ylabel=label,title=label.split(' [')[0]+' demand')
    ax.legend(fontsize=9)
for sign in [-1,1]: axs[1,0].axhline(sign*LIM['stroke_m']*500,color='#b74134',ls='--')
for signal,label in [(raw_accel,'source'),(earthquake_requested['a'],'processed requested'),(earthquake['a'],'scaled replay')]:
    ff,aa=amplitude_spectrum(t,signal/G);axs[0,1].plot(ff,aa,label=label)
axs[0,1].axvspan(10,15,color='#b74134',alpha=.08)
axs[0,1].set(xlim=(0,15),xlabel='Frequency [Hz]',ylabel='Acceleration amplitude [g]',title='Fourier spectrum (not a response spectrum)')
axs[0,1].legend(fontsize=8)
save_figure(fig,'06_earthquake_conditioning')
""")

md(r"""
### 8 · Elastic earthquake response and motor demand

Floor acceleration is **absolute** acceleration ($\ddot x_b+\ddot u$). Story drift is displacement
between adjacent floors; floor displacement relative to the table is a different quantity. Both are shown.
Large drift warns that the assumed elastic specimen may cease to represent the physical structure;
no allowable drift or material strength has been specified here.
""")

code(r"""
fig,axs=plt.subplots(2,2,figsize=(12,8))
axs[0,0].plot(t,earthquake['a']/G,label='table',color='#102740',lw=1.5)
for j in range(3):
    axs[0,0].plot(t,earthquake['floor_a'][:,j]/G,label=f'floor {j+1}',lw=.9,alpha=.8)
    axs[0,1].plot(t,earthquake['u'][:,j]*1000,label=f'floor {j+1}')
story_drifts=np.diff(np.column_stack([np.zeros(len(t)),earthquake['u']]),axis=1)
for j in range(3): axs[1,0].plot(t,story_drifts[:,j]*1000,label=f'story {j+1}')
axs[1,1].plot(t,earthquake['force'],label='with specimen reaction')
rigid_eq=base_response({key:earthquake[key] for key in ('t','x','v','a')},STAGE)
axs[1,1].plot(t,rigid_eq['force'],alpha=.7,label='same motion, rigid payload')
axs[1,1].text(.02,.97,f'Peak force screen: ±{LIM["peak_force_N"]:.1f} N',transform=axs[1,1].transAxes,
              va='top',fontsize=9,color='#9b3b35')
for ax,title,ylabel in zip(axs.flat,['Absolute acceleration','Floor displacement relative to table','Interstory drift','Required motor force'],
                          ['Acceleration [g]','Relative displacement [mm]','Story drift [mm]','Force [N]']):
    ax.set(xlabel='Time [s]',ylabel=ylabel,title=title);ax.legend(fontsize=8,ncol=2)
save_figure(fig,'07_earthquake_response')
show_player(earthquake,'Earthquake replay: table and resonant specimen',
            f'{record_label}. Scale {earthquake_scale:.3f}×. Prescribed table; required force.',
            'earthquake_animation.html',MOTOR,STAGE)
""")

md(r"""
### 9 · Response spectrum: which oscillators respond most strongly?

Each point represents a separate single-degree-of-freedom oscillator driven by the same processed record,
with **5% damping**, initially at rest. $S_d=\max|u|$, pseudo-acceleration $PSA=\omega_n^2S_d$,
and true absolute spectral acceleration $S_a=\max|\ddot u+a_b|$ are different quantities.
Two oscillator periods of zero-input ringdown are appended when finding the peak response.
The spectrum's horizontal axis is **oscillator natural frequency**, not input FFT frequency. Oscillators
above 10 Hz can still respond to a band-limited input. Vertical markers locate the specimen's modes;
the specimen uses its own 3% default damping and need not match this 5% spectrum exactly.
""")

code(r"""
spectrum_f=np.geomspace(.3,15,100)
spectra_requested=response_spectrum(t,earthquake_requested['a'],spectrum_f,.05)
spectra_replay=spectra_requested*earthquake_scale
fig,axs=plt.subplots(1,2,figsize=(12,5))
axs[0].semilogx(spectrum_f,spectra_requested[:,1]/G,label='requested PSA')
axs[0].semilogx(spectrum_f,spectra_replay[:,1]/G,label='replay PSA',lw=2)
axs[0].semilogx(spectrum_f,spectra_replay[:,2]/G,ls='--',label='replay true absolute Sa')
axs[0].axhline(np.max(abs(earthquake['a']))/G,color='#102740',ls=':',label='replay PGA')
axs[0].set(xlabel='Oscillator natural frequency [Hz]',ylabel='Spectral acceleration [g]',title='5% damped elastic response spectrum')
axs[1].semilogx(spectrum_f,spectra_requested[:,0]*1000,label='requested Sd')
axs[1].semilogx(spectrum_f,spectra_replay[:,0]*1000,label='replay Sd',lw=2)
axs[1].set(xlabel='Oscillator natural frequency [Hz]',ylabel='Peak relative displacement [mm]',title='Spectral displacement')
for ax in axs:
    for f in MODES['frequency_Hz']:ax.axvline(f,ls=':',color='#a278a4',alpha=.6)
    ax.legend(fontsize=9)
save_figure(fig,'08_response_spectrum')
pd.DataFrame({'natural_frequency_Hz':spectrum_f,'Sd_m':spectra_replay[:,0],
              'PSA_m_s2':spectra_replay[:,1],'absolute_Sa_m_s2':spectra_replay[:,2]}).to_csv(OUT/'response_spectrum.csv',index=False)
""")

md(r"""
### 10 · Drive, temperature, energy and repetition

For a sinusoidally commutated three-phase motor, define $i_{rms,eq}=F/K_f$. This is the phase RMS equivalent
of instantaneous force, not the instantaneous sinusoidal phase current. A conservative voltage sum bound is
$$V_{LL,pk}\le K_e|v|+\sqrt6\left[R_{hot}|i|+L\left(|\dot i|+
\frac{2\pi|v|}{\tau_{NN}}|i|\right)\right].$$
The code **uses the right-hand side as required headroom**; exceeding it may be overly conservative.
It includes current slew and electrical rotation. It is not a vendor force–speed map or a PWM/dq model.
The force/current conversion above continuous current is a linear approximation. Verify it using motor/drive data.

Copper heating uses $P_{Cu}=3R_{hot}(F/K_f)^2$, with resistance conservatively evaluated at the maximum
coil temperature. A lumped RC model uses the catalog thermal resistance and time constant.
The repeated-event curve solves the periodic steady state for back-to-back copies of this event, with **no idle**.
This is more informative than only showing a single event starting cold. No thermal protection action is simulated.
Mechanical power $Fv<0$ indicates energy returned to the drive; supply/regeneration capacity is not specified.
""")

code(r"""
fig,axs=plt.subplots(2,3,figsize=(14,8))
current=earthquake['force']/MOTOR.force_constant_N_Arms
axs[0,0].plot(t,current)
axs[0,0].text(.02,.97,f'Peak current rating: ±{min(MOTOR.peak_current_Arms,STAGE.drive_peak_current_Arms):.2f} A',
              transform=axs[0,0].transAxes,va='top',fontsize=8,color='#9b3b35')
axs[0,0].set(xlabel='Time [s]',ylabel='Signed phase RMS equivalent [A]',title='Motor current demand')
axs[0,1].plot(t,earthquake_audit['voltage_bound_V'])
axs[0,1].text(.02,.97,f'Available estimate: {LIM["voltage_V"]:.1f} V',transform=axs[0,1].transAxes,va='top',fontsize=9,color='#9b3b35')
axs[0,1].set(xlabel='Time [s]',ylabel='Line-to-line peak voltage [V]',title='Conservative voltage bound')
axs[0,2].plot(t,earthquake_audit['cold_temperature_C']-STAGE.mount_temperature_C,label='first event, cold start')
axs[0,2].plot(t,earthquake_audit['repeated_temperature_C']-STAGE.mount_temperature_C,label='back-to-back steady cycle')
axs[0,2].set(xlabel='Time [s]',ylabel='Temperature rise above mount [K]',title='Thermal RC estimate')
axs[0,2].legend(fontsize=8)
power=earthquake['force']*earthquake['v']
axs[1,0].plot(t,power);axs[1,0].fill_between(t,power,0,where=power<0,color='#d5772e',alpha=.25)
axs[1,0].set(xlabel='Time [s]',ylabel='Mechanical power [W]',title='Negative power requires regeneration handling')
labels=list(earthquake_audit['ratios']);positions=np.arange(len(labels))
axs[1,1].barh(positions-.18,list(requested_audit['ratios'].values()),height=.36,label='requested',alpha=.5)
axs[1,1].barh(positions+.18,list(earthquake_audit['ratios'].values()),height=.36,label='scaled replay')
axs[1,1].axvline(1,color='#b74134',ls='--')
axs[1,1].set(yticks=positions,yticklabels=[s.replace('_',' ') for s in labels],xlabel='Demand / screen limit',title='All limits must pass')
axs[1,1].legend(fontsize=8)
axs[1,2].axis('off')
axs[1,2].text(0,1,
    f'REPLAY AUDIT\n\nPeak force: {earthquake_audit["peak_force_N"]:.2f} N\n'
    f'RMS force: {earthquake_audit["rms_force_N"]:.2f} N\n'
    f'Peak current equivalent: {earthquake_audit["peak_current_Arms"]:.2f} A\n'
    f'RMS current over event: {earthquake_audit["rms_current_Arms"]:.2f} A\n'
    f'Copper heat / event: {earthquake_audit["copper_energy_J"]:.1f} J\n'
    f'Peak returned mechanical power: {earthquake_audit["peak_regen_power_W"]:.2f} W\n\n'
    f'Screen outcome: {"PASS (conditional)" if earthquake_audit["passes"] else "EXCEEDS LIMIT"}',
    va='top',fontsize=10,linespacing=1.8)
save_figure(fig,'09_drive_and_thermal_audit')
""")

md(r"""
### 11 · What happens when the command exceeds the actuator?

A separate rigid-table demonstration closes an ideal PD position/velocity loop around the plant, with
inverse-dynamics feedforward and a peak-force cap. The nominal controller parameter is 20 Hz; it is an
**assumed controller setting**, not a measured bandwidth. The default command intentionally asks for ±12 mm
at 10 Hz, beyond the default usable travel and force capability. Actual simulated motion then departs from
the command and gains distortion.

This demonstration isolates **force saturation**. It omits voltage saturation, current-loop delay, encoder
noise and hard-stop impacts. Any overtravel is flagged and represents an invalid hardware trajectory;
the simulation continues mathematically to explain the distortion. It is not a proposed test procedure.
""")

code(r"""
overload_command=harmonic_motion(time_vector(4,DT_S),[(10,.012,0)])
overload,unclipped_force=force_limited_servo(overload_command,MOTOR,STAGE)
overload_audit=assess(overload,MOTOR,STAGE)
fig,axs=plt.subplots(1,3,figsize=(14,4.8))
axs[0].plot(overload['t'],overload_command['x']*1000,label='command')
axs[0].plot(overload['t'],overload['x']*1000,label='force-limited response')
for sign in [-1,1]:axs[0].axhline(sign*LIM['stroke_m']*500,color='#b74134',ls=':')
axs[0].set(xlim=(3,3.5),xlabel='Time [s]',ylabel='Displacement [mm]',title='Tracking error under saturation')
axs[0].legend(fontsize=8)
axs[1].plot(overload['t'],unclipped_force,label='controller request',alpha=.65)
axs[1].plot(overload['t'],overload['force'],label='applied force')
axs[1].set(xlim=(3,3.5),xlabel='Time [s]',ylabel='Force [N]',title='Force is clipped; position is integrated')
axs[1].legend(fontsize=8)
mask=overload['t']>=2
for signal,label in [(overload_command['a'],'command'),(overload['a'],'force-limited response')]:
    ff,aa=amplitude_spectrum(overload['t'][mask],signal[mask]/G)
    axs[2].semilogy(ff,np.maximum(aa,1e-7),label=label)
axs[2].set(xlim=(0,60),ylim=(1e-5,10),xlabel='Frequency [Hz]',ylabel='Acceleration amplitude [g]',title='Saturation introduces extra frequencies')
axs[2].legend(fontsize=8)
save_figure(fig,'10_force_saturation')
display(Markdown(f'**Actual trajectory travel utilization: {overload_audit["ratios"]["travel"]:.2f}.** '
                 'Values above 1 would exceed the assumed available travel. This example is excluded from the feasible envelope.'))
""")

md(r"""
### 12 · Damping and stiffness sensitivity

Resonance predictions depend on the specimen. These variations hold total mass fixed and show why measured
natural frequencies and damping matter. Increasing stiffness moves the modes; increasing damping reduces
resonant amplification. The motor's own force ratings do not change.
""")

code(r"""
fig,axs=plt.subplots(1,2,figsize=(12,5))
for zeta in [.01,.03,.08]:
    s=replace(SPECIMEN,damping_ratios=(zeta,)*3)
    e=harmonic_envelope(FREQ,MOTOR,STAGE,s)
    axs[0].plot(FREQ,e['amplitude_m']*1000,label=f'{zeta*100:g}% damping')
for factor in [.6,1.,1.6]:
    s=replace(SPECIMEN,story_stiffness_N_m=tuple(np.array(SPECIMEN.story_stiffness_N_m)*factor))
    e=harmonic_envelope(FREQ,MOTOR,STAGE,s)
    axs[1].plot(FREQ,abs(e['impedance_N_m'])/1000,label=f'{factor:g}× story stiffness')
for ax,title in zip(axs,['Damping changes resonance depth','Stiffness shifts the resonant modes']):
    ax.set(xlabel='Frequency [Hz]',ylabel='One-sided amplitude [mm]',xlim=(0,10),title=title);ax.legend(fontsize=9)
axs[1].set_ylabel('Required peak force per mm [N/mm]')
save_figure(fig,'11_parameter_sensitivity')
""")

md(r"""
### 13 · Optional live explorer

This control panel requires an active notebook kernel and `ipywidgets`. It previews a frequency envelope
when **Update preview** is pressed; it does not rewrite the configuration cell or the exported study.
To update all graphs, earthquake results and saved artifacts, edit the main input cell and run all cells again.
The standalone HTML report contains the saved results; its animation players work without Python.
""")

code(r"""
try:
    import ipywidgets as widgets
    motor_choice=widgets.Dropdown(options=list(assemblies),description='Assembly:')
    mass_control=widgets.FloatSlider(value=max(.7,STAGE.total_mass_kg),min=.7,max=max(3.,STAGE.total_mass_kg),step=.05,description='Mass [kg]:',continuous_update=False)
    damping_control=widgets.FloatSlider(value=.03,min=.01,max=.15,step=.005,readout_format='.3f',description='Damping:',continuous_update=False)
    stiffness_control=widgets.FloatSlider(value=1,min=.4,max=2,step=.05,description='Stiffness ×:',continuous_update=False)
    button=widgets.Button(description='Update preview',button_style='info')
    preview=widgets.Output()
    def update_preview(_):
        with preview:
            preview.clear_output(wait=True)
            motor,stage=assemblies[motor_choice.value]
            stage=replace(stage,total_mass_kg=mass_control.value)
            specimen=replace(SPECIMEN,damping_ratios=(damping_control.value,)*3,
                             story_stiffness_N_m=tuple(np.array(SPECIMEN.story_stiffness_N_m)*stiffness_control.value))
            er=harmonic_envelope(FREQ,motor,stage)
            ef=harmonic_envelope(FREQ,motor,stage,specimen)
            fig,ax=plt.subplots(figsize=(10,4))
            ax.plot(FREQ,er['amplitude_m']*1000,label='Rigid')
            ax.plot(FREQ,ef['amplitude_m']*1000,label='Elastic specimen')
            ax.set(xlabel='Frequency [Hz]',ylabel='One-sided amplitude [mm]',title=f'{motor_choice.value} | {stage.total_mass_kg:.2f} kg');ax.legend()
            plt.show();plt.close(fig)
    button.on_click(update_preview)
    display(widgets.VBox([widgets.HBox([motor_choice,mass_control]),widgets.HBox([damping_control,stiffness_control]),button,preview]))
except ImportError:
    print('Optional explorer unavailable. Install ipywidgets or use the configuration cell.')
""")

md(r"""
### 14 · Numerical validation and traceable exports

The companion tests check Newton's law, sinusoidal RMS force, modal eigenpairs and effective-mass closure,
coupled force balance, free-vibration energy decay, convergence to harmonic steady state, force-saturated
integration, response-spectrum resonance, thermal periodic state, signal derivatives and units, and input validation.
Run `py -3.13 -m unittest discover -s tests -v` from the repository.

The checks below also verify this run's physical mass closure, replay limits and time-resolution sensitivity.
They do not validate an unmeasured plant or substitute for a frequency-response test of the built table.
""")

code(r"""
np.testing.assert_allclose(MODES['effective_mass_kg'].sum(),sum(SPECIMEN.masses_kg),rtol=1e-12)
assert earthquake_audit['passes'], 'Scaled replay must satisfy its sizing screens.'
assert np.max(abs(earthquake['x'])) <= LIM['stroke_m']/2 + 1e-12
# Resample the exactly band-limited input at half the timestep, then repeat the specimen solution.
from scipy.signal import resample
eq_dt=float(np.median(np.diff(earthquake_input['t'])))
n_fine=2*len(earthquake_input['t'])
fine_motion={'t':np.arange(n_fine)*(eq_dt/2)}
for key in ('x','v','a'):fine_motion[key]=resample(earthquake_input[key],n_fine)
fine_response=base_response(fine_motion,STAGE,SPECIMEN)
force_error=np.max(abs(fine_response['force'][::2]-earthquake_requested['force']))/max(1e-12,np.max(abs(fine_response['force'])))
assert force_error<.01, f'Timestep refinement changed peak-normalized force by {force_error:.2%}.'
print(f'Modal mass closure: PASS | replay screens: PASS | timestep refinement force error: {force_error:.4%}')

history=pd.DataFrame({'time_s':t,'table_displacement_m':earthquake['x'],'table_velocity_m_s':earthquake['v'],
                      'table_acceleration_m_s2':earthquake['a'],'motor_force_N':earthquake['force'],
                      'current_phase_rms_equivalent_A':current,'voltage_bound_V':earthquake_audit['voltage_bound_V'],
                      'temperature_cold_C':earthquake_audit['cold_temperature_C'],
                      'temperature_repeating_C':earthquake_audit['repeated_temperature_C']})
for j in range(3):
    history[f'floor_{j+1}_absolute_acceleration_m_s2']=earthquake['floor_a'][:,j]
    history[f'floor_{j+1}_relative_displacement_m']=earthquake['u'][:,j]
history.to_csv(OUT/'earthquake_replay.csv',index=False)
envelopes=pd.DataFrame({'frequency_Hz':FREQ,'rigid_amplitude_m':rigid['amplitude_m'],
                        'flexible_amplitude_m':flex['amplitude_m'],
                        'rigid_limiting_factor':rigid['limiting'],'flexible_limiting_factor':flex['limiting']})
envelopes.to_csv(OUT/'frequency_envelopes.csv',index=False)
""")

md(r"""
### 15 · Engineering interpretation

A frequency and mass specification alone is incomplete: amplitude, duration/duty cycle, tracking tolerance,
and specimen properties determine whether a particular motion can be reproduced. The envelope makes those
tradeoffs explicit. The values below are generated from the current inputs.
""")

code(r"""
ten_hz=float(harmonic_envelope([10],MOTOR,STAGE)['amplitude_m'][0])
minimum_index=int(np.argmin(flex['amplitude_m'][1:]))+1
flex_note=('Travel limits every sampled frequency for this particular elastic specimen; the damping sensitivity plot shows how a less damped specimen changes that outcome.'
           if np.all(flex['limiting']=='travel') else 'The limiting condition depends on frequency; see the elastic envelope and sensitivity plots.')
summary=f'''**{MOTOR.name}, {STAGE.total_mass_kg:.2f} kg total moving mass**

- Rigid-payload sustained sinusoid at 10 Hz: **±{ten_hz*1000:.2f} mm**, or **{(2*np.pi*10)**2*ten_hz/G:.2f} g peak**, under the selected screens.
- Assumed geometric travel: **{LIM['stroke_m']*1000:.1f} mm total**, subject to assembly verification.
- Elastic specimen modes: **{', '.join(f'{f:.2f}' for f in MODES['frequency_Hz'])} Hz**.
- Smallest elastic-specimen amplitude envelope within the sampled 0–10 Hz band: **±{flex['amplitude_m'][minimum_index]*1000:.2f} mm** at **{FREQ[minimum_index]:.2f} Hz**.
- Earthquake demonstration replay: **{earthquake_scale:.3f}×** the processed request, **{np.max(abs(earthquake['a']))/G:.3f} g PGA**; largest replay utilization **{max(earthquake_audit['ratios'].values()):.2f}**.

**Decision:** the assembly offers a calculable 0–10 Hz operating envelope, but an unconditional requirement pass awaits a motion-amplitude/acceleration specification and measured plant/drive data.

{flex_note}

**Next engineering measurements:** usable full-force travel; complete moving mass; guide/cable losses;
fixture and specimen modal frequencies/damping; closed-loop gain and phase across 0–10 Hz; tracking error
under specimen reaction; coil temperature at the intended repetition rate; drive current/voltage and regeneration capacity.
Use the resulting data to replace the assumptions here.
'''
display(Markdown(summary))
(OUT/'engineering_summary.md').write_text(summary,encoding='utf-8')
report={'motor':MOTOR.name,'mass_kg':STAGE.total_mass_kg,'assumed_stroke_mm':LIM['stroke_m']*1000,
        'rigid_10Hz_amplitude_mm':ten_hz*1000,'mode_frequencies_Hz':MODES['frequency_Hz'].tolist(),
        'earthquake_scale':earthquake_scale,'replay_PGA_g':float(np.max(abs(earthquake['a']))/G),
        'earthquake_utilization':{k:float(v) for k,v in earthquake_audit['ratios'].items()},
        'timestep_force_error_fraction':float(force_error)}
(OUT/'results_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
""")

md(r"""
### References and model scope

1. [Tecnotion UF series](https://www.tecnotion.com/products/ironless-motors-uf-series/): coil and yoke naming.
2. [Tecnotion ironless brochure v1.4, pp. 14–15](https://www.tecnotion.com/wp-content/uploads/2025/11/Ironless_brochure_English_v1.4.pdf): UF3/UF6 ratings and dimensions.
3. [Tecnotion simulation tool](https://www.tecnotion.com/simtool): follow-up manufacturer sizing and force–speed verification.
4. [USGS NSMP data processing](https://escweb.wr.usgs.gov/nsmp-data/processing.html): baseline, integration and response-spectrum context.

The equations are implemented in `shaker_physics.py`. Assumptions include a horizontal axis, linear elastic
specimen, fixed ground/frame, viscous guide losses, known prescribed table motion (except the separate
saturation example), and an ideal lumped thermal path. No real earthquake record, physical motor test,
measured control bandwidth, material failure prediction, multi-axis coupling or full electronics simulation
is implied. At frequencies where predicted specimen deformations are large, the linear model needs reassessment.

**Artifacts:** numbered PNG/SVG figures, three offline HTML animation players, CSV data, configuration JSON,
results JSON, and a generated engineering summary. Keep the notebook beside `shaker_physics.py` when sharing
an editable copy. The report and animation HTML files can be shared independently.
""")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    nb=nbf.v4.new_notebook(cells=cells,metadata={
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.13'},
    })
    path=ROOT/'linearMotor.ipynb'
    nbf.write(nb,path)
    print(f'Wrote {path.name}: {len(cells)} cells',flush=True)
    if args.execute:
        from nbclient import NotebookClient
        from export_linear_motor_report import export_report
        client=NotebookClient(nb,timeout=240,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}})
        client.execute()
        nbf.write(nb,path)
        output=export_report(path)
        print(f'Executed all cells. Wrote {output}',flush=True)


if __name__=='__main__':
    main()
