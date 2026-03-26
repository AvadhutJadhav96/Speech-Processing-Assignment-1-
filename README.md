# Speech Processing Assignment 1 - Question 1

This repo contains my manual implementation for the first question of Speech Assignment 1. It extracts MFCCs from scratch, checks spectral leakage for different windows, finds voiced/unvoiced boundaries, and compares them against Wav2Vec2 alignments.

## Setup

1. Clone the repo:
   ```bash
   git clone https://github.com/AvadhutJadhav96/Speech_Assignment1.git
   cd Speech_Assignment1
   ```

2. (Optional but recommended) Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```

4. Add your audio file:
   Create a folder named `data` in the main directory and place your audio file inside it, named `test.wav`.

## How to Run

Run the scripts in this exact order from your terminal:

### 1. MFCC Extraction
```bash
python mfcc_manual.py
```
Runs the manual extraction engine and prints the final MFCC shape.

### 2. Spectral Leakage & SNR
```bash
python leakage_snr.py
```
Prints the leakage ratio and SNR for rectangular, hamming, and hanning windows.

### 3. Voiced/Unvoiced Detection
```bash
python voiced_unvoiced.py
```
Pops up a plot showing the audio waveform with the voiced regions marked in red. Close the plot to end the script.

### 4. Phonetic Mapping & RMSE
```bash
python phonetic_mapping.py
```
Runs the Wav2Vec2 model, prints the transcription, and gives the RMSE difference between the manual and model boundaries.