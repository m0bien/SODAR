%% SODAR Transmitter 
% This Tx should generate the waveform and playit in infinite loop, while
% also write it to MEMMAPFILE. It should be able to generate atleast two
% types of waveforms: Noise and FMCW. 
%
% Date: 27/11/2017

%% Configuration file content
TypeWave = 0; % three type of waveforms for the time being, 0 FMCW, 1 Noise and 2 LFM 
% DESIGNING THE WAVEFORM
% The known parameters are: maximum range, speed of sound, range resolution
Rmax = 2; % meters
dR   = 0.01; % 1 cm
c    = 332; % m/s
SF   = 10;

%% Transmit waveforms based on config file parameters
switch TypeWave
    case 0
        % FMCW waveform
        [WAVOUT, Fs, Fb, BW, Tsw] = SODAR_FMCW(Rmax, dR, c, SF);        
    case 1
        % noise waveform
        
    case 2
        % LFM waveform
    case 3
        % selected music file
        
    otherwise
        error('Please enter correct code');
end
%% Run infinite loop to keep sending the selected signal



xlswrite('FMCWwaveform.xls', real(WAVOUT)');
%% Results to confirm TX output
figure(1); hold off;
plot(real(WAVOUT)); hold on; plot(imag(WAVOUT),'r');

NFFT = 2048;
figure(2);
plot(Fs*(0:NFFT-1)/NFFT, 10*log10(abs(fft(WAVOUT, NFFT))));

figure(3);
spectrogram(WAVOUT,128,120,128,Fs); % Display the spectrogram
