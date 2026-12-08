import pytest

from sodar.audio import is_headphones, pick_device


def dev(index, name, n_in=0, n_out=0, hostapi=2, rate=48000.0):
    return dict(index=index, name=name, max_input_channels=n_in, max_output_channels=n_out,
                hostapi=hostapi, default_samplerate=rate)


# what this PC lists with Bluetooth headphones connected
DEVICES = [
    dev(1, "Microsoft Sound Mapper - Output", n_out=2, hostapi=0),
    dev(4, "CR270BU       (HD Audio Driver ", n_out=2, hostapi=0),
    dev(5, "Headphones (V-113)", n_out=2, hostapi=0),
    dev(14, "CR270BU       (HD Audio Driver for Display Audio)", n_out=2),
    dev(15, "Headphones (V-113)", n_out=2, rate=44100.0),
    dev(16, "Microphone (2- Logitech Webcam C930e)", n_in=2),
    dev(17, "Microphone (Realtek(R) Audio)", n_in=2),
    dev(18, "Headset (V-113)", n_in=1, rate=8000.0),
]


@pytest.mark.parametrize("name", ["Headphones (V-113)", "Headset (V-113)", "Bluetooth Speaker",
                                  "Headset (@System32\\drivers\\bthhfenum.sys,#2;%1 Hands-Free%0"])
def test_headphones_are_recognised(name):
    assert is_headphones(name)


def test_bluetooth_default_speaker_is_replaced_by_the_monitor():
    assert pick_device(DEVICES, 2, "output", 15, 48000) == 14
    assert pick_device(DEVICES, 0, "output", 5, 48000) == 4      # MME fallback; not the Sound Mapper


def test_headset_default_mic_is_replaced():
    assert pick_device(DEVICES, 2, "input", 18, 48000) == 16


def test_usable_default_is_kept():
    assert pick_device(DEVICES, 2, "input", 17, 48000) == 17


def test_default_is_kept_when_there_is_nothing_else():
    assert pick_device([DEVICES[4]], 2, "output", 15, 48000) == 15


def test_no_device_of_that_kind():
    assert pick_device([], 2, "output", -1, 48000) is None


def test_lost_signal_message_names_the_likely_cause():
    from sodar.cli import lost_signal_message

    assert "headphones" in lost_signal_message(1, "Headphones (V-113)", False)
    assert "Audio enhancements" in lost_signal_message(1, "CR270BU", False)
    exclusive = lost_signal_message(1, "CR270BU", True)
    assert "volume" in exclusive and "enhancements" not in exclusive
