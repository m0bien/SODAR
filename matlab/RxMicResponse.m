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
%play(pchirp);
pause(2);
mychirp = double(getaudiodata(rchirp, 'int16'))/2^(BitsPerSample-1);
%play(mychirp);

figure(1); plot(mychirp);
figure(2); plot(10*log10(abs(fft(macchirp))));
