"""SI-unit physics for linearMotor.ipynb. No network or hardware control.

Frequency limits are sizing screens for prescribed motion, not servo validation.
The voltage model is a conservative sum bound for a sinusoidally commutated motor.
"""
from dataclasses import dataclass, replace
from html import escape
import json

import numpy as np
from scipy.linalg import eigh
from scipy.interpolate import CubicSpline
from scipy.integrate import solve_ivp
from scipy.signal import detrend, lsim, windows

G = 9.80665


def _positive(name, value, zero=False):
    if not np.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}.")


@dataclass(frozen=True)
class Motor:
    name: str = "Tecnotion UF3"
    continuous_force_N: float = 19.5
    peak_force_N: float = 42.5
    max_speed_m_s: float = 5.1
    force_constant_N_Arms: float = 12.3
    continuous_current_Arms: float = 1.58
    peak_current_Arms: float = 3.5
    back_emf_Vpk_ll_per_m_s: float = 10.1
    resistance_phase_ohm_25C: float = 3.5
    inductance_phase_H: float = 0.00124
    electrical_pitch_m: float = 0.024
    max_bus_voltage_V: float = 60.0
    coil_length_m: float = 0.049
    coil_mass_kg: float = 0.045
    thermal_resistance_K_W: float = 2.4
    thermal_time_constant_s: float = 34.0
    max_coil_temperature_C: float = 110.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if name != "name":
                _positive(name, value)
        if self.continuous_force_N > self.peak_force_N:
            raise ValueError("Continuous force cannot exceed peak force.")
        if self.continuous_current_Arms > self.peak_current_Arms:
            raise ValueError("Continuous current cannot exceed peak current.")


@dataclass(frozen=True)
class Stage:
    # TOTAL includes the coil, carriage, fixture, cable contribution and specimen.
    total_mass_kg: float = 1.0
    track_length_m: float = 0.072
    end_clearance_m: float = 0.002  # each end; engineering assumption
    verified_stroke_m: float | None = None  # total peak-to-peak, if measured
    guide_damping_Ns_m: float = 2.0
    guide_stiffness_N_m: float = 0.0
    force_derating: float = 0.90
    bus_voltage_V: float = 60.0
    voltage_utilization: float = 0.90
    drive_peak_current_Arms: float = 3.5
    drive_continuous_current_Arms: float = 1.58
    mount_temperature_C: float = 20.0

    def __post_init__(self):
        for name in ("total_mass_kg", "track_length_m", "force_derating",
                     "bus_voltage_V", "voltage_utilization", "drive_peak_current_Arms",
                     "drive_continuous_current_Arms"):
            _positive(name, getattr(self, name))
        for name in ("end_clearance_m", "guide_damping_Ns_m", "guide_stiffness_N_m"):
            _positive(name, getattr(self, name), zero=True)
        if not np.isfinite(self.mount_temperature_C):
            raise ValueError("Mount temperature must be finite.")
        if self.verified_stroke_m is not None:
            _positive("verified_stroke_m", self.verified_stroke_m)
        if not 0 < self.force_derating <= 1 or not 0 < self.voltage_utilization <= 1:
            raise ValueError("Derating and voltage utilization must lie in (0, 1].")


@dataclass(frozen=True)
class Structure:
    masses_kg: tuple = (0.2, 0.2, 0.2)
    story_stiffness_N_m: tuple = (159.46, 159.46, 159.46)
    damping_ratios: tuple = (0.03, 0.03, 0.03)

    def __post_init__(self):
        n = len(self.masses_kg)
        if not n or len(self.story_stiffness_N_m) != n or len(self.damping_ratios) != n:
            raise ValueError("Provide one mass, stiffness and modal damping ratio per floor.")
        for name, values in vars(self).items():
            for value in values:
                _positive(name, value)


def stroke(motor, stage):
    value = stage.verified_stroke_m
    if value is None:
        value = stage.track_length_m - motor.coil_length_m - 2 * stage.end_clearance_m
    _positive("usable total stroke (track must exceed coil plus clearances)", value)
    return value


def limits(motor, stage):
    if stage.total_mass_kg < motor.coil_mass_kg:
        raise ValueError("Total moving mass is smaller than the motor coil alone.")
    if stage.bus_voltage_V > motor.max_bus_voltage_V:
        raise ValueError("Bus voltage exceeds the motor rating.")
    if stage.mount_temperature_C >= motor.max_coil_temperature_C:
        raise ValueError("Mount temperature must be below the coil temperature limit.")
    kf = motor.force_constant_N_Arms
    # Continuous force additionally reduced for a warmer mounting surface.
    thermal_factor = min(1.0, np.sqrt((motor.max_coil_temperature_C-stage.mount_temperature_C)
                                    / (motor.max_coil_temperature_C-20.0)))
    return dict(
        stroke_m=stroke(motor, stage),
        peak_force_N=min(motor.peak_force_N * stage.force_derating,
                         kf * min(motor.peak_current_Arms, stage.drive_peak_current_Arms)),
        continuous_force_N=min(motor.continuous_force_N * stage.force_derating * thermal_factor,
                               kf * min(motor.continuous_current_Arms,
                                        stage.drive_continuous_current_Arms)),
        speed_m_s=motor.max_speed_m_s,
        voltage_V=stage.bus_voltage_V * stage.voltage_utilization,
    )


def hot_resistance(motor):
    return motor.resistance_phase_ohm_25C * (1 + 0.00393*(motor.max_coil_temperature_C-25))


def modal_properties(structure):
    m = np.asarray(structure.masses_kg, float)
    k = np.asarray(structure.story_stiffness_N_m, float)
    n = len(m)
    # Story drifts: u1, u2-u1, u3-u2, ...
    B = np.eye(n) - np.eye(n, k=-1)
    M, K = np.diag(m), B.T @ np.diag(k) @ B
    eig, phi = eigh(K, M)  # phi.T M phi = I
    wn = np.sqrt(eig)
    for j in range(n):
        if phi[-1, j] < 0:
            phi[:, j] *= -1
    C = M @ phi @ np.diag(2*np.asarray(structure.damping_ratios)*wn) @ phi.T @ M
    gamma = phi.T @ m
    return dict(M=M, K=K, C=C, phi=phi, wn=wn, frequency_Hz=wn/(2*np.pi),
                participation=gamma, effective_mass_kg=gamma**2,
                effective_mass_fraction=gamma**2/m.sum())


def validate_mass(stage, structure):
    if structure is not None and sum(structure.masses_kg) >= stage.total_mass_kg:
        raise ValueError("Specimen mass must be less than total mass; leave mass for the platform.")


def frequency_response(frequency_Hz, stage, structure=None):
    """U/Y relative floor displacement and F/Y motor impedance [N/m]."""
    validate_mass(stage, structure)
    f = np.atleast_1d(np.asarray(frequency_Hz, float))
    if np.any(~np.isfinite(f)) or np.any(f < 0):
        raise ValueError("Frequencies must be finite and nonnegative.")
    w = 2*np.pi*f
    Z = stage.guide_stiffness_N_m + 1j*w*stage.guide_damping_Ns_m - stage.total_mass_kg*w*w
    H = np.zeros((len(f), 0), complex)
    if structure is not None:
        p = modal_properties(structure)
        m = np.asarray(structure.masses_kg)
        H = np.array([np.linalg.solve(p['K']-wi*wi*p['M']+1j*wi*p['C'], wi*wi*m)
                      for wi in w])
        Z -= w*w*(H @ m)
    return H, Z


def harmonic_envelope(frequency_Hz, motor, stage, structure=None):
    """Steady sinusoidal amplitude; f=0 is a static-offset screen, not vibration."""
    f = np.atleast_1d(np.asarray(frequency_Hz, float))
    H, Z = frequency_response(f, stage, structure)
    w, z = 2*np.pi*f, np.abs(Z)
    lim = limits(motor, stage)
    def divide(a, b):
        return np.divide(a, b, out=np.full_like(b, np.inf), where=b>1e-14)
    cont_multiplier = np.where(f == 0, 1.0, np.sqrt(2.0))
    kf = motor.force_constant_N_Arms
    # V <= Ke v + sqrt(6)[R i + L (|di/dt| + we |i|)]
    # For harmonic motion: p*A + q*A^2. Sum-of-maxima bound, deliberately conservative.
    p = motor.back_emf_Vpk_ll_per_m_s*w + np.sqrt(6)*z/kf*(hot_resistance(motor)+motor.inductance_phase_H*w)
    q = np.sqrt(6)*motor.inductance_phase_H*(2*np.pi/motor.electrical_pitch_m)*w*z/kf
    denom = p + np.sqrt(p*p + 4*q*lim['voltage_V'])
    voltage_amplitude = divide(2*lim['voltage_V'], denom)
    components = dict(
        travel=np.full_like(f, lim['stroke_m']/2),
        speed=divide(lim['speed_m_s'], w),
        peak_force=divide(lim['peak_force_N'], z),
        continuous_force=divide(cont_multiplier*lim['continuous_force_N'], z),
        voltage=voltage_amplitude,
    )
    values = np.array(list(components.values()))
    amplitude = values.min(axis=0)
    return dict(frequency_Hz=f, amplitude_m=amplitude, acceleration_m_s2=w*w*amplitude,
                limiting=np.array(list(components))[np.argmin(values, axis=0)],
                components=components, impedance_N_m=Z, relative_transfer=H)


def time_vector(duration_s, dt_s):
    _positive("duration_s", duration_s)
    _positive("dt_s", dt_s)
    return np.arange(round(duration_s/dt_s)+1)*dt_s


def validate_time(t):
    t = np.asarray(t, float)
    if t.ndim != 1 or len(t) < 3 or not np.all(np.isfinite(t)):
        raise ValueError("Time must contain at least three finite samples.")
    dt = np.diff(t)
    if np.any(dt <= 0) or not np.allclose(dt, dt[0], rtol=1e-5, atol=1e-10):
        raise ValueError("Time must increase uniformly; resample the source explicitly first.")
    return t, float(dt[0])


def harmonic_motion(t, components):
    """Each component is (frequency_Hz, ONE-SIDED amplitude_m, phase_rad)."""
    t, dt = validate_time(t)
    x, v, a = np.zeros((3, len(t)))
    for frequency, amplitude, phase in components:
        _positive("frequency", frequency, zero=True)
        _positive("amplitude", amplitude, zero=True)
        if frequency >= 0.5/dt or not np.isfinite(phase):
            raise ValueError("Harmonic exceeds Nyquist or has an invalid phase.")
        w = 2*np.pi*frequency
        x += amplitude*np.sin(w*t+phase)
        v += amplitude*w*np.cos(w*t+phase)
        a -= amplitude*w*w*np.sin(w*t+phase)
    return dict(t=t, x=x, v=v, a=a)


def base_response(motion, stage, structure=None):
    """Prescribed table motion, specimen initially at relative rest; exact LTI FOH."""
    validate_mass(stage, structure)
    t, dt = validate_time(motion['t'])
    x, v, a = (np.asarray(motion[key], float) for key in ('x','v','a'))
    if any(y.shape != t.shape or not np.all(np.isfinite(y)) for y in (x,v,a)):
        raise ValueError("Motion arrays must be finite and match time.")
    n = 0 if structure is None else len(structure.masses_kg)
    u, ud, udd = (np.zeros((len(t), n)) for _ in range(3))
    force = stage.total_mass_kg*a + stage.guide_stiffness_N_m*x + stage.guide_damping_Ns_m*v
    if n:
        p = modal_properties(structure)
        mi = np.diag(1/np.asarray(structure.masses_kg))
        A = np.block([[np.zeros((n,n)), np.eye(n)], [-mi@p['K'], -mi@p['C']]])
        B = np.r_[np.zeros(n), -np.ones(n)][:, None]
        _, state, _ = lsim((A, B, np.eye(2*n), np.zeros((2*n,1))), a, t-t[0])
        u, ud = state[:, :n], state[:, n:]
        udd = -(u@p['K'].T + ud@p['C'].T)@mi - a[:, None]
        force = force + udd@np.asarray(structure.masses_kg)
    return dict(**motion, u=u, ud=ud, udd=udd, force=force,
                floor_x=x[:, None]+u, floor_a=a[:, None]+udd)


def voltage_bound(force, velocity, t, motor):
    """Upper bound on line-line peak voltage; not a dq drive simulation."""
    i = np.asarray(force)/motor.force_constant_N_Arms
    di = np.gradient(i, t, edge_order=2)
    we = 2*np.pi*np.abs(velocity)/motor.electrical_pitch_m
    return (motor.back_emf_Vpk_ll_per_m_s*np.abs(velocity) + np.sqrt(6)*(
        hot_resistance(motor)*np.abs(i) + motor.inductance_phase_H*(np.abs(di)+we*np.abs(i))))


def thermal_history(force, t, motor, stage, periodic=False):
    """Hot-resistance lumped RC. periodic=True: same record repeats with no idle."""
    t, dt = validate_time(t)
    power = 3*hot_resistance(motor)*(np.asarray(force)/motor.force_constant_N_Arms)**2
    decay = np.exp(-dt/motor.thermal_time_constant_s)
    rise = np.zeros_like(power)
    for j in range(1,len(t)):
        rise[j] = decay*rise[j-1] + (1-decay)*motor.thermal_resistance_K_W*(power[j]+power[j-1])/2
    if periodic:
        initial_rise = rise[-1]/(-np.expm1(-(t[-1]-t[0])/motor.thermal_time_constant_s))
        rise += initial_rise*np.exp(-(t-t[0])/motor.thermal_time_constant_s)
    return stage.mount_temperature_C+rise


def assess(response, motor, stage):
    lim = limits(motor, stage)
    t, dt = validate_time(response['t'])
    F, v = response['force'], response['v']
    rms_force = np.sqrt(np.trapezoid(F*F,t)/(t[-1]-t[0]))
    V = voltage_bound(F,v,t,motor)
    cold = thermal_history(F,t,motor,stage)
    repeated = thermal_history(F,t,motor,stage,periodic=True)
    ratios = dict(
        travel=np.max(np.abs(response['x']))/(lim['stroke_m']/2),
        speed=np.max(np.abs(v))/lim['speed_m_s'],
        peak_force=np.max(np.abs(F))/lim['peak_force_N'],
        continuous_force=rms_force/lim['continuous_force_N'],
        voltage=np.max(V)/lim['voltage_V'],
        repeated_temperature=(np.max(repeated)-stage.mount_temperature_C)/
                             (motor.max_coil_temperature_C-stage.mount_temperature_C),
    )
    return dict(ratios=ratios, passes=all(r <= 1+1e-9 for r in ratios.values()),
                limiting=max(ratios, key=ratios.get), peak_force_N=np.max(np.abs(F)),
                rms_force_N=rms_force, peak_current_Arms=np.max(np.abs(F))/motor.force_constant_N_Arms,
                rms_current_Arms=rms_force/motor.force_constant_N_Arms,
                voltage_bound_V=V, cold_temperature_C=cold, repeated_temperature_C=repeated,
                peak_mechanical_power_W=np.max(F*v), peak_regen_power_W=max(0.,-np.min(F*v)),
                copper_energy_J=np.trapezoid(3*hot_resistance(motor)*(F/motor.force_constant_N_Arms)**2,t))


def scale_response(response, factor):
    _positive("scale", factor, zero=True)
    return {key: value.copy() if key=='t' else value*factor for key,value in response.items()}


def replay_scale(response, motor, stage, utilization=0.85):
    """Largest attenuation <=1 satisfying all repeated-duty screens with margin.

    Temperature rise scales quadratically; voltage includes linear and quadratic terms.
    """
    if not 0 < utilization <= 1:
        raise ValueError("utilization must be in (0,1].")
    original = assess(response,motor,stage)
    # Bisection reuses exact linear model scaling; no trajectory clipping.
    lo, hi = 0., 1.
    for _ in range(40):
        mid = (lo+hi)/2
        trial = scale_response(response,mid)
        ratios = {k:v*mid for k,v in original['ratios'].items()}
        ratios['repeated_temperature'] = original['ratios']['repeated_temperature']*mid*mid
        ratios['voltage'] = np.max(voltage_bound(trial['force'],trial['v'],trial['t'],motor))/limits(motor,stage)['voltage_V']
        if max(ratios.values()) <= utilization:
            lo = mid
        else:
            hi = mid
    return lo


def condition_acceleration(t, acceleration, low_Hz=0.4, high_Hz=10.0):
    """Offline FFT band limiting / integration. Changes the record, including PGA.

    Cosine transitions: low..1.5*low and .8*high..high. DC removed.
    The reconstructed x/v/a share EXACTLY the same spectrum and time axis.
    DFT implies periodic endpoints, not zero velocity/displacement at endpoints.
    """
    t, dt = validate_time(t)
    a = np.asarray(acceleration,float)
    if a.shape != t.shape or not np.all(np.isfinite(a)):
        raise ValueError("Acceleration must be finite and match time.")
    if not 0 < 1.5*low_Hz < 0.8*high_Hz < high_Hz < 0.5/dt:
        raise ValueError("Require 0 < 1.5*low < .8*high < high < Nyquist.")
    f = np.fft.rfftfreq(len(t),dt)
    gain = np.zeros_like(f)
    middle = (f >= 1.5*low_Hz)&(f <= .8*high_Hz)
    low = (f > low_Hz)&(f < 1.5*low_Hz)
    high = (f > .8*high_Hz)&(f < high_Hz)
    gain[middle] = 1
    gain[low] = .5*(1-np.cos(np.pi*(f[low]-low_Hz)/(.5*low_Hz)))
    gain[high] = .5*(1+np.cos(np.pi*(f[high]-.8*high_Hz)/(.2*high_Hz)))
    Af = np.fft.rfft(detrend(a)*windows.tukey(len(a),0.15))*gain
    w = 2*np.pi*f
    Vf, Xf = np.zeros_like(Af), np.zeros_like(Af)
    Vf[1:] = Af[1:]/(1j*w[1:])
    Xf[1:] = -Af[1:]/w[1:]**2
    x = np.fft.irfft(Xf,n=len(t))
    x -= (x.max()+x.min())/2  # center in symmetric travel; changes only DC offset
    return dict(t=t-t[0], x=x, v=np.fft.irfft(Vf,n=len(t)), a=np.fft.irfft(Af,n=len(t)))


def synthetic_earthquake(duration_s=24.0, dt_s=0.002, target_pga_g=0.35, seed=496):
    """Reproducible illustrative signal; NOT an observed/design earthquake."""
    _positive("target PGA", target_pga_g)
    t = time_vector(duration_s,dt_s)
    rng = np.random.default_rng(seed)
    envelope = np.sin(np.pi*t/duration_s)**2
    raw = envelope*(rng.standard_normal(len(t)) + .8*np.sin(2*np.pi*1.3*t)
                    + .5*np.sin(2*np.pi*3.7*t+.4) + .4*np.sin(2*np.pi*7.2*t))
    raw *= target_pga_g*G/np.max(np.abs(raw))
    motion = condition_acceleration(t,raw)
    factor = target_pga_g*G/np.max(np.abs(motion['a']))
    # Explicitly normalize the processed DEMO to requested PGA.
    motion = {k:v if k=='t' else v*factor for k,v in motion.items()}
    return motion, raw


def load_acceleration_csv(path, units='g', low_Hz=.4, high_Hz=10.):
    """CSV header: time_s,acceleration. Explicit units: g, m/s2 or cm/s2."""
    scales = {'g':G,'m/s2':1.,'cm/s2':.01}
    if units not in scales:
        raise ValueError("units must be 'g', 'm/s2', or 'cm/s2'.")
    data = np.genfromtxt(path,delimiter=',',names=True,encoding='utf-8-sig')
    if data.dtype.names != ('time_s','acceleration'):
        raise ValueError("CSV columns must be exactly time_s,acceleration.")
    t, raw = data['time_s'],data['acceleration']*scales[units]
    return condition_acceleration(t,raw,low_Hz,high_Hz),raw


def amplitude_spectrum(t, values):
    t, dt = validate_time(t)
    window = windows.hann(len(t),sym=False)
    y = np.asarray(values)-np.mean(values)
    amp = 2*np.abs(np.fft.rfft(y*window))/window.sum()
    amp[0] /= 2
    if len(t)%2==0:
        amp[-1] /= 2
    return np.fft.rfftfreq(len(t),dt),amp


def response_spectrum(t, acceleration, frequencies_Hz, damping_ratio=.05):
    """SDOF Sd, pseudo-Sa=w^2*Sd, true absolute Sa; include two periods of ringdown."""
    t, dt = validate_time(t)
    _positive("damping_ratio", damping_ratio)
    out = []
    for f in frequencies_Hz:
        _positive("oscillator frequency", f)
        w = 2*np.pi*f
        steps = int(np.ceil(2/f/dt))
        extended_t = np.arange(len(t)+steps)*dt
        extended_a = np.r_[acceleration,np.zeros(steps)]
        A = np.array([[0.,1.],[-w*w,-2*damping_ratio*w]])
        _, state, _ = lsim((A,np.array([[0.],[-1.]]),np.eye(2),np.zeros((2,1))),
                           extended_a,extended_t)
        u, v = state.T
        sd = np.max(np.abs(u))
        out.append((sd,w*w*sd,np.max(np.abs(-w*w*u-2*damping_ratio*w*v))))
    return np.asarray(out)


def force_limited_servo(motion, motor, stage, bandwidth_Hz=20., damping_ratio=.9):
    """Rigid table, ideal current loop, inverse-dynamics + PD, peak-force cap.

    No voltage/current-loop dynamics or hard-stop impacts. An overtravel trajectory
    is invalid hardware motion and is flagged by assess; never 'fixed' by clipping x.
    """
    t, dt = validate_time(motion['t'])
    _positive("bandwidth",bandwidth_Hz)
    if dt*2*np.pi*bandwidth_Hz > .5:
        raise ValueError("Reduce timestep for the selected controller bandwidth.")
    m, c, k = stage.total_mass_kg, stage.guide_damping_Ns_m, stage.guide_stiffness_N_m
    wc = 2*np.pi*bandwidth_Hz
    kp, kd = m*wc*wc, 2*damping_ratio*m*wc
    peak = limits(motor,stage)['peak_force_N']
    target = np.column_stack([motion['x'],motion['v'],motion['a']])
    state = np.zeros((len(t),2)); state[0] = target[0,:2]
    force = np.zeros(len(t)); requested = np.zeros(len(t))
    def rhs(y,ref):
        desired = m*ref[2]+c*ref[1]+k*ref[0]+kp*(ref[0]-y[0])+kd*(ref[1]-y[1])
        F = np.clip(desired,-peak,peak)
        return np.array([y[1],(F-c*y[1]-k*y[0])/m]),F,desired
    reference = CubicSpline(t,target,axis=0)
    solution = solve_ivp(lambda now,y:rhs(y,reference(now))[0],(t[0],t[-1]),state[0],
                         t_eval=t,method='DOP853',max_step=dt,rtol=1e-9,atol=1e-11)
    if not solution.success:
        raise RuntimeError(solution.message)
    state = solution.y.T
    for j in range(len(t)):
        _,force[j],requested[j] = rhs(state[j],target[j])
    a = (force-c*state[:,1]-k*state[:,0])/m
    result = dict(t=t,x=state[:,0],v=state[:,1],a=a,force=force)
    return result,requested


def animation_document(response, title, subtitle, force_limit_N=None, stroke_m=None):
    """Offline canvas player with physical displacements and synchronized traces."""
    t = response['t']
    # At least 20 animation samples per 10 Hz cycle; playback interpolates samples.
    stride = max(1,int(round(1/(200*np.median(np.diff(t))))))
    idx = np.unique(np.r_[np.arange(0,len(t),stride),len(t)-1])
    floor = response.get('floor_x',np.empty((len(t),0)))
    data = dict(t=t[idx].tolist(),x=(response['x'][idx]*1000).tolist(),
                floors=(floor[idx]*1000).tolist(),a=(response['a'][idx]/G).tolist(),
                force=response['force'][idx].tolist(),limit=force_limit_N,
                halfstroke=None if stroke_m is None else stroke_m*500)
    document = r'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><style>
*{box-sizing:border-box}body{margin:0;padding:22px;font:15px system-ui,sans-serif;background:#f3f6fa;color:#102740}
h2{margin:0 0 8px;font-size:24px}p{margin:5px 0 14px;color:#4d647b;line-height:1.5}
.card{background:white;border:1px solid #dce5ee;border-radius:14px;padding:16px;max-width:1200px;margin:auto}
.plots{display:grid;grid-template-columns:1fr 1fr;gap:16px}canvas{width:100%;height:310px;background:#fff}
.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-top:12px}button,select{padding:8px 14px;border-radius:7px;border:1px solid #b9c9d8;background:#fff;color:#102740}
button{background:#136e82;color:white;cursor:pointer}input{flex:1;min-width:160px;accent-color:#136e82}.readout{font-variant-numeric:tabular-nums;background:#edf4fa;padding:12px;border-radius:8px;margin-top:12px;line-height:1.6}
@media(max-width:700px){.plots{grid-template-columns:1fr}body{padding:8px}}
</style></head><body><div class="card"><h2>__TITLE__</h2><p>__SUBTITLE__</p>
<div class="plots"><canvas id="scene"></canvas><canvas id="trace"></canvas></div>
<div class="controls"><button id="play">Play</button><button id="reset">Reset</button><label>Speed <select id="speed"><option value="0.05">0.05×</option><option value="0.1" selected>0.1×</option><option value="0.25">0.25×</option><option value="1">1×</option></select></label><input id="scrub" aria-label="Simulation time" type="range" min="0" max="10000" value="0"></div>
<div class="readout" id="readout"></div><p style="font-size:12px;margin-top:10px">Horizontal motion is magnified to fit the scene; vertical geometry is schematic. Numeric displacements are physical. Slow playback prevents 10 Hz motion appearing stationary.</p></div>
<script>
const d=__DATA__;
const scene=document.getElementById('scene'),trace=document.getElementById('trace');
const scrub=document.getElementById('scrub'),play=document.getElementById('play'),speed=document.getElementById('speed');
let elapsed=d.t[0],running=false,last=null;
const end=d.t[d.t.length-1],start=d.t[0];
let span=Math.max(1,d.halfstroke||0); for(let j=0;j<d.x.length;j++){span=Math.max(span,Math.abs(d.x[j]));for(const v of d.floors[j])span=Math.max(span,Math.abs(v));} span*=1.2;
let accelerationMax=.01; for(const value of d.a)accelerationMax=Math.max(accelerationMax,Math.abs(value));
function context(canvas){const w=canvas.clientWidth,h=canvas.clientHeight,ratio=devicePixelRatio||1;if(canvas.width!==Math.round(w*ratio)||canvas.height!==Math.round(h*ratio)){canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);}const c=canvas.getContext('2d');c.setTransform(ratio,0,0,ratio,0,0);c.clearRect(0,0,w,h);c.font='12px system-ui';return [c,w,h];}
function line(c,x1,y1,x2,y2,color,width=2){c.beginPath();c.moveTo(x1,y1);c.lineTo(x2,y2);c.strokeStyle=color;c.lineWidth=width;c.stroke();}
function sample(){let lo=0,hi=d.t.length-1;while(hi-lo>1){const m=(lo+hi)>>1;if(d.t[m]<=elapsed)lo=m;else hi=m;}const r=(elapsed-d.t[lo])/(d.t[hi]-d.t[lo]);const mix=a=>a[lo]*(1-r)+a[hi]*r;return {x:mix(d.x),a:mix(d.a),force:mix(d.force),floor:d.floors[lo].map((v,j)=>v*(1-r)+d.floors[hi][j]*r)};}
function draw(){const s=sample();let [c,w,h]=context(scene);const scale=(w*.32)/span,center=w/2,base=h-65,n=s.floor.length,step=185/Math.max(n,1);
c.fillStyle='#102740';c.fillText('TABLE + ELASTIC SPECIMEN',12,18);line(c,25,base+30,w-25,base+30,'#8ca1b5',5);
if(d.halfstroke){for(const sign of [-1,1]){const xx=center+sign*d.halfstroke*scale;line(c,xx,base+22,xx,base+43,'#c97726');}c.fillStyle='#8b5b2d';c.fillText('Travel: ±'+d.halfstroke.toFixed(2)+' mm',12,h-8);}
c.setLineDash([4,4]);line(c,center,35,center,base+35,'#c1cfdb',1);c.setLineDash([]);
const xx=center+s.x*scale;c.fillStyle='#136e82';c.fillRect(xx-55,base-8,110,18);c.fillStyle='#102740';c.fillText('table',xx-15,base+24);
let previous=xx,py=base-8;for(let j=0;j<n;j++){const yy=base-(j+1)*step,fx=center+s.floor[j]*scale;line(c,previous-30,py,fx-30,yy,'#879bad',3);line(c,previous+30,py,fx+30,yy,'#879bad',3);c.fillStyle=['#e3a12e','#a86aaf','#3c86b5'][j%3];c.fillRect(fx-42,yy-7,84,14);c.fillStyle='#102740';c.fillText('m'+(j+1),fx+48,yy+4);previous=fx;py=yy;}
[c,w,h]=context(trace);const left=45,right=w-12,top=35,bottom=h-40,mid=(top+bottom)/2;c.fillStyle='#102740';c.fillText('TABLE ACCELERATION / TIME',12,18);
for(let j=-1;j<=1;j++){const yy=mid-j*(bottom-top)/2;line(c,left,yy,right,yy,'#dde5ed',1);c.fillStyle='#607489';c.fillText((j*accelerationMax).toFixed(2),3,yy+4);}
c.beginPath();const jump=Math.max(1,Math.floor(d.t.length/1600));for(let j=0;j<d.t.length;j+=jump){const xx=left+(d.t[j]-start)/(end-start)*(right-left),yy=mid-d.a[j]/accelerationMax*(bottom-top)/2;if(j===0)c.moveTo(xx,yy);else c.lineTo(xx,yy);}c.strokeStyle='#136e82';c.lineWidth=1.5;c.stroke();
const cursor=left+(elapsed-start)/(end-start)*(right-left);line(c,cursor,top,cursor,bottom,'#dd7139',2);c.fillStyle='#607489';c.fillText('0 s',left,bottom+22);c.fillText(end.toFixed(1)+' s',right-35,bottom+22);c.fillText('g',4,top-10);
const over=(d.limit&&Math.abs(s.force)>d.limit)||(d.halfstroke&&Math.abs(s.x)>d.halfstroke);document.getElementById('readout').textContent='t = '+elapsed.toFixed(3)+' s  |  table = '+s.x.toFixed(2)+' mm  |  acceleration = '+s.a.toFixed(3)+' g  |  required force = '+s.force.toFixed(2)+' N'+(s.floor.length?'  |  top relative drift = '+(s.floor.at(-1)-s.x).toFixed(2)+' mm':'')+(over?'  |  LIMIT EXCEEDED':'');document.getElementById('readout').style.color=over?'#b13624':'#102740';scrub.value=10000*(elapsed-start)/(end-start);}
play.onclick=()=>{running=!running;play.textContent=running?'Pause':'Play';last=null;};document.getElementById('reset').onclick=()=>{elapsed=start;running=false;play.textContent='Play';draw();};scrub.oninput=()=>{elapsed=start+(end-start)*Number(scrub.value)/10000;last=null;draw();};
function tick(now){if(running&&last!==null){elapsed+=(now-last)/1000*Number(speed.value);if(elapsed>end)elapsed=start;draw();}last=now;requestAnimationFrame(tick);}window.addEventListener('resize',draw);draw();requestAnimationFrame(tick);
</script></body></html>'''
    return document.replace('__TITLE__',escape(title)).replace('__SUBTITLE__',escape(subtitle)).replace('__DATA__',json.dumps(data,separators=(',',':')))


def embedded_player(document, height=580):
    return '<iframe title="Vibration simulation player" style="width:100%;border:0" height="'+str(height)+'" srcdoc="'+escape(document,quote=True)+'"></iframe>'
