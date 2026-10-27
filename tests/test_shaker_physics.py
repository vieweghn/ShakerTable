"""Independent physical identities and numerical convergence checks."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from shaker_physics import (
    G, Motor, Stage, Structure, amplitude_spectrum, assess, base_response,
    condition_acceleration, force_limited_servo, frequency_response, harmonic_envelope,
    harmonic_motion, limits, load_acceleration_csv, modal_properties, replay_scale,
    response_spectrum, scale_response, stroke, synthetic_earthquake,
    thermal_history, time_vector,
)


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.motor, self.stage, self.structure = Motor(), Stage(), Structure()

    def test_sinusoidal_newton_law_and_rms(self):
        stage = replace(self.stage,guide_damping_Ns_m=0)
        r = base_response(harmonic_motion(time_vector(2,.001),[(10,.005,0)]),stage)
        self.assertAlmostEqual(np.max(np.abs(r['force'])),1*.005*(2*np.pi*10)**2,10)
        self.assertAlmostEqual(assess(r,self.motor,stage)['rms_force_N'],
                               .005*(2*np.pi*10)**2/np.sqrt(2),10)

    def test_stroke_and_zero_frequency(self):
        self.assertAlmostEqual(stroke(self.motor,self.stage),.019)
        e = harmonic_envelope([0,10],self.motor,self.stage)
        self.assertAlmostEqual(e['amplitude_m'][0],.0095)
        self.assertEqual(e['acceleration_m_s2'][0],0)
        self.assertTrue(np.all(np.isfinite(e['amplitude_m'])))
        stiff = replace(self.stage,guide_stiffness_N_m=10000)
        dc = harmonic_envelope([0],self.motor,stiff)
        self.assertAlmostEqual(dc['amplitude_m'][0],limits(self.motor,stiff)['continuous_force_N']/10000)

    def test_modal_orthogonality_and_mass_completeness(self):
        p = modal_properties(self.structure)
        np.testing.assert_allclose(p['phi'].T@p['M']@p['phi'],np.eye(3),atol=1e-13)
        np.testing.assert_allclose(p['K']@p['phi'],p['M']@p['phi']@np.diag(p['wn']**2),atol=1e-10)
        self.assertAlmostEqual(p['effective_mass_kg'].sum(),.6,13)
        np.testing.assert_allclose(p['frequency_Hz'],[2,5.60387547,8.09783468],rtol=5e-5)

    def test_coupled_force_balance(self):
        motion = harmonic_motion(time_vector(2,.002),[(2,.001,0)])
        r = base_response(motion,self.stage,self.structure)
        p = modal_properties(self.structure)
        np.testing.assert_allclose(r['udd']@p['M']+r['ud']@p['C']+r['u']@p['K'],
                                   -motion['a'][:,None]*np.asarray(self.structure.masses_kg),atol=2e-13)
        expected = .4*motion['a'] + r['floor_a']@np.asarray(self.structure.masses_kg) + 2*motion['v']
        np.testing.assert_allclose(r['force'],expected,atol=2e-14)

    def test_time_domain_converges_to_frequency_domain(self):
        freq,amp = 2.,.001
        _,Z = frequency_response([freq],self.stage,self.structure)
        errors = []
        for dt in (.008,.004,.002):
            r = base_response(harmonic_motion(time_vector(40,dt),[(freq,amp,0)]),self.stage,self.structure)
            mask = r['t']>=36
            basis = np.column_stack([np.sin(2*np.pi*freq*r['t'][mask]),np.cos(2*np.pi*freq*r['t'][mask])])
            coefficients = np.linalg.lstsq(basis,r['force'][mask],rcond=None)[0]
            measured = coefficients[0]+1j*coefficients[1]
            errors.append(abs(measured-amp*Z[0])/abs(amp*Z[0]))
        self.assertLess(errors[-1],.001)
        self.assertLess(errors[-1],errors[0]/5)

    def test_free_vibration_energy_decays(self):
        # Check continuous energy balance for arbitrary states, independently of integrator.
        p=modal_properties(self.structure)
        u=np.array([.001,-.002,.003]); v=np.array([.02,.03,-.01])
        acc=np.linalg.solve(p['M'],-p['C']@v-p['K']@u)
        dE=v@p['M']@acc+v@p['K']@u
        self.assertAlmostEqual(dE,-v@p['C']@v,14)
        self.assertLess(dE,0)

    def test_signal_processing_derivatives_and_band_limit(self):
        motion,_ = synthetic_earthquake(duration_s=8)
        n=len(motion['t']); w=2*np.pi*np.fft.rfftfreq(n,.002)
        xf=np.fft.rfft(motion['x']); vf=np.fft.rfft(motion['v']); af=np.fft.rfft(motion['a'])
        np.testing.assert_allclose(1j*w*xf,vf,atol=1e-10)
        np.testing.assert_allclose(1j*w*vf,af,atol=1e-9)
        self.assertLess(np.max(np.abs(af[w>2*np.pi*10])),1e-10)
        self.assertAlmostEqual(np.max(np.abs(motion['a']))/G,.35,12)

    def test_replay_scale_satisfies_all_screens(self):
        motion,_=synthetic_earthquake(duration_s=8)
        r=base_response(motion,self.stage,self.structure)
        s=replay_scale(r,self.motor,self.stage,.85)
        self.assertGreater(s,0); self.assertLessEqual(s,1)
        audit=assess(scale_response(r,s),self.motor,self.stage)
        self.assertLessEqual(max(audit['ratios'].values()),.85000001)
        self.assertTrue(audit['passes'])

    def test_response_spectrum_against_resonant_solution(self):
        t=time_vector(30,.002); f=2.; z=.05; a=np.sin(2*np.pi*f*t)
        result=response_spectrum(t,a,[f],z)[0]
        self.assertAlmostEqual(result[1],1/(2*z),delta=.005)
        self.assertAlmostEqual(result[2],np.sqrt(1+(2*z)**2)/(2*z),delta=.005)

    def test_periodic_thermal_solution_constant_force(self):
        from shaker_physics import hot_resistance
        t=time_vector(10,.01); F=np.full_like(t,10.)
        expected=20+3*hot_resistance(self.motor)*(10/12.3)**2*2.4
        np.testing.assert_allclose(thermal_history(F,t,self.motor,self.stage,True),expected,atol=1e-10)

    def test_servo_force_limit_and_refinement(self):
        results=[]
        for dt in (.002,.001):
            motion=harmonic_motion(time_vector(2,dt),[(10,.012,0)])
            r,_=force_limited_servo(motion,self.motor,self.stage)
            self.assertLessEqual(np.max(np.abs(r['force'])),limits(self.motor,self.stage)['peak_force_N']+1e-10)
            results.append(r)
        np.testing.assert_allclose(results[0]['x'],results[1]['x'][::2],atol=6e-5)

    def test_input_validation_and_csv_units(self):
        with self.assertRaises(ValueError): Motor(continuous_force_N=-1)
        with self.assertRaises(ValueError): Stage(total_mass_kg=0)
        with self.assertRaises(ValueError): stroke(self.motor,replace(self.stage,track_length_m=.04))
        with self.assertRaises(ValueError): limits(self.motor,replace(self.stage,bus_voltage_V=100))
        with self.assertRaises(ValueError): frequency_response([1],replace(self.stage,total_mass_kg=.5),self.structure)
        with self.assertRaises(ValueError): condition_acceleration([0,1,1],[0,0,0])
        with self.assertRaises(ValueError): condition_acceleration([0,.1,.2],[0,0,0],high_Hz=10)
        with tempfile.TemporaryDirectory() as folder:
            t=time_vector(4,.002); a=np.sin(2*np.pi*2*t)
            p=Path(folder)/'record.csv'
            np.savetxt(p,np.column_stack([t,a]),delimiter=',',header='time_s,acceleration',comments='')
            motion,raw=load_acceleration_csv(p,units='g')
            np.testing.assert_allclose(raw,a*G)
            other=condition_acceleration(t,a*G)
            np.testing.assert_allclose(motion['a'],other['a'])

    def test_spectrum_amplitude_normalization(self):
        t=np.arange(0,4,.002); f,amp=amplitude_spectrum(t,3*np.sin(2*np.pi*5*t))
        self.assertAlmostEqual(amp[np.argmin(abs(f-5))],3.,12)


if __name__=='__main__':
    unittest.main(verbosity=2)
