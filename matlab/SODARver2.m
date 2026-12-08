%% SODAR version 2
% After learning from SODAR phase-I, this attempt is to improve SODAR in
% order to allow processing of different type of waveforms and show a
% real-time R-D map of the scene. 
% This is the main file of the project. Rest of the files are supposedly
% called in this file. 

% SODAR bandwidth is from 300Hz to 18kHz which is 15kHz. 
% maximum range is 2 meters. Speed of sound is 332m/s. 
% Sound will take t = s/c = 2/332 seconds to reach 2 meters ( 12 milli seconds). 
% Considering 60 milliseconds for one sweep
% sweep slope is 15kHz/60e-3 = 25e4

% check 2 things:
% 1. Reduced bandwidth effect 
% 2. short term FFT

clear all; close all; clc;
%% Diagnostics: 
% First we try to experiment with different sounds like chirp
Fs = 44.1e3; % sampling frequency
Ts = 1/Fs;
T = 1; % 100ms of total time
n = 0:Ts:T-Ts;
f0 = 4000;
Fmax = 6e3-f0; % chirp max
nchirp = n;
BitsPerSample = 16;
Nchan = 1;
% gen chirp
%load mcchirp;
%Ychirp = macchirp/10; %
macchirp = cos(2*pi*f0*n + 2*pi*Fmax/T*nchirp.^2/2).';
% play and record objects
pchirp = audioplayer(macchirp, Fs);
rchirp = audiorecorder(Fs, BitsPerSample, Nchan);

% play and record
record(rchirp);     % speak into microphone...
play(pchirp);
pause(2);
mychirp = double(getaudiodata(rchirp, 'int16'))/2^(BitsPerSample-1);
%play(mychirp);

% try to capture the peaks of correlation to estimate the delay in the
% receive chirp
Ychirp = macchirp;
Ychirp = [Ychirp; zeros(length(mychirp) - length(Ychirp), 1)];
[Rxy, lags] = xcorr((Ychirp), mychirp);
tic;
Rxy = ifft((fft(Ychirp)).*fft(mychirp));
toc;
Rxx = ifft(conj(fft(Ychirp)).*fft(Ychirp));

h = fir1(64, [f0/(Fs/2)-100/(Fs/2) f0/(Fs/2)+100/(Fs/2)]);
mychirp = filter(h, 1, mychirp);
Blk = 472/4 ;
Nblk = floor(length(mychirp)/Blk);
MYCHIRP = reshape(mychirp(1:Blk*Nblk), Blk, Nblk);

MYCHIRPDEM = (MYCHIRP(:, 19)*ones(1, Nblk)).*MYCHIRP;
h = fir1(64, 100/Fs);
MYCHIRPDEM = filter(h, 1, MYCHIRPDEM);

MYCHIRPFFT = fft(MYCHIRPDEM);

figure(1);
Nl = length(Ychirp);
plot(Fs*(0:Nl-1)/(Nl), 10*log10(abs(fft(Ychirp)))); hold on; 
plot(Fs*(0:length(mychirp)-1)/length(mychirp), 10*log10(abs(fft(mychirp))));
figure(2);
imagesc(10*log10(abs(MYCHIRPFFT)));