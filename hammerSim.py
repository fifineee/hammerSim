import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button
import sounddevice as sd
import threading

class AudioOscillator:
    def __init__(self, fs=44100):
        self.fs = fs
        self.freq = 440.0 
        self.volume = 0.0 
        self.phase = 0.0
        self.stream = None
        self.is_playing = False

    def callback(self, outdata, frames, time, status):
        if status:
            print(status)
            
        if not self.is_playing or self.volume == 0:
            outdata.fill(0)
            return

        chunk_phases = np.arange(frames) * (2 * np.pi * self.freq / self.fs) + self.phase
        
        signal = 0.1 * np.sin(chunk_phases)
        outdata[:] = signal.reshape(-1, 1)
        self.phase = (self.phase + frames * (2 * np.pi * self.freq / self.fs)) % (2 * np.pi)

    def start(self):
        if self.stream is None:
            self.stream = sd.OutputStream(channels=1, samplerate=self.fs, callback=self.callback)
            self.stream.start()
        self.is_playing = True
        self.volume = 1.0

    def stop(self):
        self.is_playing = False
        self.volume = 0.0

    def set_frequency(self, f):
        self.freq = np.clip(f, 50, 2000)

class BeamSimulation:
    def __init__(self):
        self.L = 1.0          
        self.c = 0.5          
        self.s = 0.1          
        self.v0 = 5.0         
        self.EI = 1.0         
        self.rho = 1.0        
        
        self.n_modes = 30     
        self.t = 0.0          
        self.dt = 0.005       
        self.is_running = False
        self.dragging = False 

        self.oscillator = AudioOscillator()

        self.nx = 200
        self.x = np.linspace(0, self.L, self.nx)
        self.modes_n = np.arange(1, self.n_modes + 1)
        self.phi_x = np.sin(np.outer(self.modes_n, np.pi * self.x / self.L))
        self.omega_n = (self.modes_n * np.pi / self.L)**2 * np.sqrt(self.EI / self.rho)
        
        self.Bn = np.zeros(self.n_modes)
        self.update_coefficients()

        self.fig, self.ax = plt.subplots(figsize=(10, 7))
        plt.subplots_adjust(bottom=0.35) 

        self.ax.set_xlim(0, self.L)
        self.ax.set_ylim(-0.5, 0.5)
        self.ax.set_title("kadai 5.16")
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.grid(True)

        self.line, = self.ax.plot(self.x, np.zeros_like(self.x), lw=2, color='blue', label='Rod')
        self.impact_line = self.ax.axvline(self.c, color='red', linestyle='--', alpha=0.6, label='Hammer')
        self.impact_area = self.ax.axvspan(self.c - self.s/2, self.c + self.s/2, color='red', alpha=0.1)
        
        self.audio_tracker, = self.ax.plot([], [], 'ro', markersize=8, alpha=0.5)

        self.time_text = self.ax.text(0.02, 0.95, '', transform=self.ax.transAxes)
        self.ax.legend(loc='upper right')

        ax_width = plt.axes([0.2, 0.2, 0.6, 0.03])
        self.slider_s = Slider(ax_width, 'Width', 0.01, 0.5, valinit=self.s)
        self.slider_s.on_changed(self.update_width)

        ax_play = plt.axes([0.3, 0.1, 0.15, 0.05])
        self.btn_play = Button(ax_play, 'Start')
        self.btn_play.on_clicked(self.toggle_play)

        ax_reset = plt.axes([0.55, 0.1, 0.15, 0.05])
        self.btn_reset = Button(ax_reset, 'Reset')
        self.btn_reset.on_clicked(self.reset_sim)

        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_drag)
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)

        self.anim = FuncAnimation(self.fig, self.animate, interval=30, blit=False)

    def update_coefficients(self):
        term1 = (4 * self.v0) / (self.omega_n * self.modes_n * np.pi)
        term2 = np.sin(self.modes_n * np.pi * self.c / self.L)
        term3 = np.sin(self.modes_n * np.pi * self.s / (2 * self.L))
        self.Bn = term1 * term2 * term3

    def get_displacement_at_x(self, t, x_target):
        phi_scalar = np.sin(self.modes_n * np.pi * x_target / self.L)
        time_part = np.sin(self.omega_n * t)
        return np.sum(self.Bn * time_part * phi_scalar)

    def get_full_displacement(self, t):
        time_part = np.sin(self.omega_n * t)
        modal_amplitudes = self.Bn * time_part
        return np.dot(modal_amplitudes, self.phi_x)

    def update_audio_frequency(self, y_val):

        y_max_ref = 0.3
        y_clamped = max(-y_max_ref, min(y_max_ref, y_val))
        freq = 440.0 * (2.0 ** (y_clamped / y_max_ref))
        
        self.oscillator.set_frequency(freq)

    def animate(self, frame):
        if self.is_running:
            self.t += self.dt

            y_full = self.get_full_displacement(self.t)
            self.line.set_ydata(y_full)

            y_c = self.get_displacement_at_x(self.t, self.c)
            self.audio_tracker.set_data([self.c], [y_c])
            self.update_audio_frequency(y_c)
            
            self.impact_area.set_visible(False)
            self.impact_line.set_alpha(0.2)
        else:
            if self.t == 0:
                self.impact_area.set_visible(True)
                self.impact_line.set_alpha(0.6)
                self.audio_tracker.set_data([], [])
                
        return self.line, self.time_text, self.audio_tracker

    def toggle_play(self, event):
        self.is_running = not self.is_running
        self.btn_play.label.set_text('Pause' if self.is_running else 'Play')
        
        if self.is_running:
            self.oscillator.start()
        else:
            self.oscillator.stop()

    def reset_sim(self, event):
        self.is_running = False
        self.oscillator.stop()
        
        self.t = 0.0
        self.btn_play.label.set_text('Start')
        self.line.set_ydata(np.zeros_like(self.x))
        self.audio_tracker.set_data([], [])
        self.impact_area.set_visible(True)
        self.impact_line.set_alpha(0.6)
        self.fig.canvas.draw_idle()

    def update_width(self, val):
        if self.t > 0: return 
        self.s = val
        self.sync_visuals()

    def on_click(self, event):
        if event.inaxes != self.ax or self.t > 0: return
        self.dragging = True
        self.c = max(0.01, min(self.L - 0.01, event.xdata))
        self.sync_visuals()

    def on_drag(self, event):
        if not self.dragging or event.inaxes != self.ax: return
        self.c = max(0.01, min(self.L - 0.01, event.xdata))
        self.sync_visuals()

    def on_release(self, event):
        self.dragging = False

    def sync_visuals(self):
        self.impact_line.set_xdata([self.c, self.c])
        if hasattr(self, 'impact_area'):
            self.impact_area.remove()
        l, r = self.c - self.s/2, self.c + self.s/2
        self.impact_area = self.ax.axvspan(l, r, color='red', alpha=0.1)
        self.update_coefficients()
        self.fig.canvas.draw_idle()

if __name__ == "__main__":
    try:
        sim = BeamSimulation()
        plt.show()
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if 'sim' in locals() and sim.oscillator.stream:
            sim.oscillator.stream.stop()
            sim.oscillator.stream.close()