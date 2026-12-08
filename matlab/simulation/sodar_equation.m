% Sodar Equation

clear all
close all
clc

%% Sodar Parameters
W = 0.1; % transmit peak power (watts)
f = 100; % center (carrier) frequency (Hz)
% Bw = 20e3; % Signal bandwidth - chirp range

DItx = 3; % transmitter(speaker) directivity gain (dBs) 
prt = 600e-3; % pulse repetition time (seconds)
tp = 600e-3; % pulse duration - on time (seconds) - should be equal to prt for CWFM
Ni = 64; % no of pulses to be integrated - assuming rectangular window
I_type = 1; % Integration type; 1 for coherent integration, 0 for non-coherent

R = 5000; % target distance (meters)
Ax = 1; % Target cross-section area (meter^2)

NL = 30; % receiver(microphone) noise level SPL (dBs)
DIrx = 0; % receiver(microphone) directivity gain (dBs)
RL = 0;  % Reverberation level (dBs)

T = 25;  % Temperature(degrees Celsius)
hr = 44; % Relative Humidity (Percentage)
ps = 1.016;  % atmospheric pressure ratio, pa/pr ratio of ambient atmospoheric pressure to the standard atmosphere.  

%% Constants
Psa = 101325; % Standard atmospheric pressure at sea level and 273k temp (pascal)
Rs = 287.058; % specific gas constant for dry air (J/(kg*K))
Wref = 1e-12; % Reference acoustic power level (watts) 
Iref = 1e-12; % Reference acoustic Intensity level (watts/m^2)
Pref = 20e-6; % Reference acoustic pressure level (pascals or N/m^2)

%% Derived Params
c = 20.0457*sqrt(T + 273.15); % speed of sound
d_air = Psa/(Rs*(T + 273.15));
Z = c*d_air; % Acoustic impedance (pascal second per cubic metre - Pa.s/m^3)
Aabs = air_absorption(f, T, hr, ps)*R; %atmospheric absorbption co-efficient

% integration gain (dB)
if(I_type)
    Gi = 10*log10(Ni);
else
    Gi = 10*log10(sqrt(Ni));
end

%% Sodar Equation

% Source Level SL
Ep = W*tp;  %Pulse energy
SL = 10*log10((Ep)/Wref) + DItx;

% Propagation Loss
TL = (20*log10(R) + 10.83 + Aabs);

% Target Strength
TS = 10*log10(Ax); 

% SPL at Target and Rx
SPL_at_target = SL - TL
SPL_at_rx = SL + TS - 2*TL

% SNR at Rx
Rx_snr = SL + TS + DIrx + Gi - 2*TL - NL