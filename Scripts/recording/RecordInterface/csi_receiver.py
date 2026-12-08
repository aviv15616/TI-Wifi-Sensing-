"""
csi_receiver.py — background UDP listener that decodes raw CSI packets from
the LaunchPad and writes them to a recording CSV.

CSIReceiver runs receiver_worker() on its own thread: binds a UDP socket,
unpacks each packet's timestamp + per-subcarrier complex CSI words, writes
a row per packet to the open CSV, and pushes per-packet magnitude vectors
onto a queue for the live heatmap/GUI to consume. Stops on a stop_event,
a packet-count limit, or a recording-duration timeout.

Instantiated by gui.py — not run directly.
"""
import socket
import struct
import csv
import time
import queue
import threading

from config import (
    UDP_IP,
    UDP_PORT,
    PACKETS_TO_SAVE,
    CSI_WORDS,
    VALID_INDICES,
    FLUSH_EVERY,
    SO_RCVBUF_BYTES,
)

# Packet layout offsets
TIMESTAMP_LEN = 4   # 4-byte little-endian device timestamp
MAC_ADDR_LEN  = 6   # 6-byte MAC address (src, then dst — both skipped)


class CSIReceiver:
    def __init__(
        self,
        csv_file,
        sample_q,
        stop_event,
        stats,
        start_record_time,
        record_duration_sec,
        on_error,
        on_finish,
    ):
        self.csv_file = csv_file
        self.sample_q = sample_q
        self.stop_event = stop_event
        self.stats = stats
        self.start_record_time = start_record_time
        self.record_duration_sec = record_duration_sec
        self.on_error = on_error
        self.on_finish = on_finish

        self.worker_thread = None

    def start(self):
        self.worker_thread = threading.Thread(
            target=self.receiver_worker,
            daemon=True
        )
        self.worker_thread.start()
        return self.worker_thread

    def receiver_worker(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        try:
            sock.bind((UDP_IP, UDP_PORT))
            sock.settimeout(0.2)

            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, SO_RCVBUF_BYTES)
            except Exception:
                pass

            csv_f = open(self.csv_file, "a", newline="")
            csv_writer = csv.writer(csv_f)

            try:
                while not self.stop_event.is_set():
                    if PACKETS_TO_SAVE is not None and self.stats["saved"] >= PACKETS_TO_SAVE:
                        break

                    if self.record_duration_sec is not None:
                        elapsed = time.time() - self.start_record_time
                        if elapsed >= self.record_duration_sec:
                            break

                    try:
                        data, _ = sock.recvfrom(2048)
                    except socket.timeout:
                        self.update_rate()
                        continue

                    min_len = 4 + 6 + 6 + CSI_WORDS * 4
                    if len(data) < min_len:
                        continue

                    now_t = time.time()
                    if now_t < self.stats["skip_end_t"]:
                        continue

                    self.stats["rx_count"] += 1
                    self.update_rate()

                    offset = 0
                    timestamp = struct.unpack("<I", data[offset:offset + TIMESTAMP_LEN])[0]
                    offset += TIMESTAMP_LEN

                    offset += MAC_ADDR_LEN  # skip source MAC
                    offset += MAC_ADDR_LEN  # skip destination MAC

                    csi_raw = data[offset:offset + CSI_WORDS * 4]

                    complex_vals_str = []
                    mags = []

                    for (word,) in struct.iter_unpack("<I", csi_raw):
                        im0 = struct.unpack("b", bytes([(word >> 0) & 0xFF]))[0]
                        re0 = struct.unpack("b", bytes([(word >> 8) & 0xFF]))[0]
                        im1 = struct.unpack("b", bytes([(word >> 16) & 0xFF]))[0]
                        re1 = struct.unpack("b", bytes([(word >> 24) & 0xFF]))[0]

                        complex_vals_str.append(f"{re0}{'+' if im0 >= 0 else ''}{im0}i")
                        complex_vals_str.append(f"{re1}{'+' if im1 >= 0 else ''}{im1}i")

                        mags.append((re0 * re0 + im0 * im0) ** 0.5)
                        mags.append((re1 * re1 + im1 * im1) ** 0.5)

                    filtered_vals = [complex_vals_str[i] for i in VALID_INDICES]

                    pkt_no = self.stats["saved"] + 1
                    csv_writer.writerow([pkt_no, timestamp] + filtered_vals)

                    if (pkt_no % FLUSH_EVERY) == 0:
                        csv_f.flush()

                    col = [mags[i] for i in VALID_INDICES]

                    try:
                        self.sample_q.put_nowait(col)
                    except queue.Full:
                        while True:
                            try:
                                self.sample_q.get_nowait()
                            except queue.Empty:
                                break

                        try:
                            self.sample_q.put_nowait(col)
                        except queue.Full:
                            pass

                    self.stats["saved"] = pkt_no
                    self.stats["last_ts"] = timestamp

            finally:
                csv_f.flush()
                csv_f.close()

        except Exception as e:
            self.on_error(str(e))

        finally:
            try:
                sock.close()
            except Exception:
                pass

            self.stop_event.set()
            self.on_finish()

    def update_rate(self):
        now_t = time.time()
        if now_t - self.stats["rx_last_t"] >= 1.0:
            self.stats["rate"] = self.stats["rx_count"] / (now_t - self.stats["rx_last_t"])
            self.stats["rx_last_t"] = now_t
            self.stats["rx_count"] = 0