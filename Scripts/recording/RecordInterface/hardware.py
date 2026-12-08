"""
hardware.py — device-facing helpers for the recorder GUI.

- UARTManager: opens/closes the LaunchPad's serial port, sends commands
  byte-by-byte (paced, to not overrun the embedded command parser), and
  streams incoming UART text back to the GUI via callbacks.
- BroadcastManager: starts/stops broadcast.py as a subprocess so the board
  has RF traffic to sample during a recording.

Instantiated by gui.py — not run directly.
"""
import subprocess
import sys
import threading

import serial
import serial.tools.list_ports

from config import BROADCAST_SCRIPT


class UARTManager:
    def __init__(self, on_text, on_error):
        self.serial_port = None
        self.uart_thread = None
        self.uart_stop_event = threading.Event()
        self.uart_connected = False

        self.on_text = on_text
        self.on_error = on_error

        self.write_lock = threading.Lock()

    @staticmethod
    def get_com_ports():
        return [p.device for p in serial.tools.list_ports.comports()]

    def connect(self, port, baud):
        if self.uart_connected:
            return True

        try:
            self.serial_port = serial.Serial(
                port=port,
                baudrate=baud,
                timeout=0.1,
                write_timeout=2
            )

            # Give the serial port a short moment to stabilize.
            # Some boards miss the first bytes immediately after opening the port.
            import time
            time.sleep(0.3)

            try:
                self.serial_port.reset_input_buffer()
                self.serial_port.reset_output_buffer()
            except Exception:
                pass

        except Exception as e:
            self.on_error(f"Could not open {port}:\n{e}")
            return False

        self.uart_connected = True
        self.uart_stop_event.clear()

        self.uart_thread = threading.Thread(
            target=self.uart_reader_worker,
            daemon=True
        )
        self.uart_thread.start()

        return True

    def disconnect(self):
        self.uart_stop_event.set()
        self.uart_connected = False

        try:
            if self.serial_port and self.serial_port.is_open:
                self.serial_port.close()
        except Exception:
            pass

        self.serial_port = None

    def is_connected(self):
        return (
            self.uart_connected
            and self.serial_port is not None
            and self.serial_port.is_open
        )

    def send_command(self, command):
        if not command:
            return False

        if not self.is_connected():
            self.on_error("UART is not connected.")
            return False

        try:
            import time

            with self.write_lock:
                # Small delay before every command.
                # This gives the TI command parser time to return to input mode.
                time.sleep(0.15)

                data = (command + "\r").encode("utf-8")

                # Send byte-by-byte instead of one big write.
                # This is slower, but much safer for embedded UART command parsers.
                for byte in data:
                    self.serial_port.write(bytes([byte]))
                    self.serial_port.flush()
                    time.sleep(0.002)

                # Small delay after command submit.
                time.sleep(0.05)

            self.on_text(f"\n> {command}\n")
            return True

        except Exception as e:
            self.on_error(f"Failed to send command:\n{e}")
            return False

    def uart_reader_worker(self):
        while not self.uart_stop_event.is_set():
            try:
                if self.serial_port and self.serial_port.is_open:
                    data = self.serial_port.readline()
                    if data:
                        try:
                            text = data.decode(errors="replace")
                        except Exception:
                            text = str(data)

                        self.on_text(text)
                else:
                    break
            except Exception as e:
                self.on_text(f"\n[UART ERROR] {e}\n")
                break
class BroadcastManager:
    def __init__(self, on_text, on_error):
        self.broadcast_proc = None
        self.broadcast_thread = None

        self.on_text = on_text
        self.on_error = on_error

    def start(self, lp_ip):
        if not BROADCAST_SCRIPT.exists():
            self.on_error(f"broadcast.py was not found:\n{BROADCAST_SCRIPT}")
            return False

        if self.broadcast_proc and self.broadcast_proc.poll() is None:
            return True

        try:
            self.broadcast_proc = subprocess.Popen(
                [
                    sys.executable,
                    str(BROADCAST_SCRIPT),
                    "--target-ip",
                    lp_ip,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            self.on_text(f"\n[BROADCAST STARTED] target={lp_ip}:5004\n")

            self.broadcast_thread = threading.Thread(
                target=self.broadcast_reader_worker,
                daemon=True
            )
            self.broadcast_thread.start()

            return True

        except Exception as e:
            self.on_error(f"Failed to start broadcast.py:\n{e}")
            return False

    def broadcast_reader_worker(self):
        try:
            if not self.broadcast_proc or not self.broadcast_proc.stdout:
                return

            for line in self.broadcast_proc.stdout:
                self.on_text(f"[BROADCAST] {line}")

        except Exception as e:
            self.on_text(f"\n[BROADCAST ERROR] {e}\n")

    def stop(self):
        if self.broadcast_proc and self.broadcast_proc.poll() is None:
            self.broadcast_proc.terminate()
            try:
                self.broadcast_proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.broadcast_proc.kill()

            self.on_text("\n[BROADCAST STOPPED]\n")

        self.broadcast_proc = None