#процент использования ии: 75
import wave
import numpy as np
import matplotlib.pyplot as plt
import time
import os
import sys
VARIANT = 28 

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FILENAME = f"{VARIANT}.wav"

def load_wav(filename):
    #загружает WAV файл.
    filepath = os.path.join(SCRIPT_DIR, filename)
    if not os.path.exists(filepath):
        sys.exit(f"Файл '{filename}' не найден в папке: {SCRIPT_DIR}")

    with wave.open(filepath, 'rb') as wf:
        params = wf.getparams()
        samples = np.frombuffer(wf.readframes(params.nframes), dtype=np.int16)

    if params.nchannels > 1:
        samples = samples[::params.nchannels]

    return samples, params.framerate

#круговая диаграмма первых N отсчётов
def plot_pie(samples, n):
    
    data = samples[:min(n, len(samples))]
    pos = np.sum(data > 100)
    neg = np.sum(data < -100)
    zero = len(data) - pos - neg

    plt.figure(figsize=(5, 5))
    plt.pie([pos, neg, zero], labels=['>100', '<-100', '≈0'], autopct='%1.1f%%')
    plt.title(f"Распределение первых {len(data)} отсчётов")
    plt.show()

#осциллограмма
def plot_oscillogram(samples, fs):
    t = np.arange(len(samples)) / fs
    plt.figure(figsize=(8, 3))
    plt.plot(t, samples, color='teal', linewidth=0.5)
    plt.title("Осциллограмма"); plt.xlabel("Время, с"); plt.ylabel("Амплитуда")
    plt.grid(True, alpha=0.3); plt.show()

#спектральный анализ
def plot_spectrum(samples, fs):
    dft = np.fft.fft(samples)
    log_mag = np.log(np.real(dft)**2 + np.imag(dft)**2 + 1e-10)
    freqs = np.fft.fftfreq(len(samples), d=1/fs)
    
    mask = freqs >= 0
    plt.figure(figsize=(8, 3))
    plt.plot(freqs[mask], log_mag[mask], color='darkorange', linewidth=1)
    plt.title("Спектральный анализ"); plt.xlabel("Частота, Гц"); plt.ylabel("ln(Re²+Im²)")
    plt.grid(True, alpha=0.3); plt.show()

#Гистограмма
def plot_histogram(samples):
    plt.figure(figsize=(8, 3))
    plt.hist(samples, bins=50, color='skyblue', edgecolor='black')
    plt.title("Гистограмма отсчётов"); plt.xlabel("Амплитуда"); plt.ylabel("Количество")
    plt.grid(True, axis='y', alpha=0.3); plt.show()

def main():
    start_time = time.time()

    try:
        n_samples = int(input("Количество отсчётов для круговой диаграммы: ").strip())
        if n_samples <= 0: raise ValueError
    except ValueError:
        sys.exit("Введите целое число больше 0")

    samples, fs = load_wav(FILENAME)

    plot_pie(samples, n_samples)
    plot_oscillogram(samples, fs)
    plot_spectrum(samples, fs)
    plot_histogram(samples)

    print(time.time() - start_time, "seconds")

main()