"""
broadcast.py — sends a steady stream of dummy UDP packets to the LaunchPad's
IP so it has RF traffic to sample CSI from. Launched as a subprocess by
hardware.py's BroadcastManager, but also runnable standalone.

Usage:
    python broadcast.py --target-ip <lp_ip> [--target-port 5004]
"""
import socket
import time
import argparse


def run_broadcast(target_ip="255.255.255.255", target_port=5004, packet_size=1470, interval_us=4000):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    if target_ip == "255.255.255.255" or target_ip.endswith(".255"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

    payload = b"X" * packet_size
    next_send = time.perf_counter()

    print(
        f"Sending packets to {target_ip}:{target_port} "
        f"at {1_000_000 / interval_us:.1f} packets/sec",
        flush=True
    )

    try:
        while True:
            sock.sendto(payload, (target_ip, target_port))

            next_send += interval_us / 1_000_000
            sleep_time = next_send - time.perf_counter()

            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                next_send = time.perf_counter()

    except KeyboardInterrupt:
        print("Stopped by user", flush=True)

    finally:
        sock.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target-ip",
        default="255.255.255.255",
        help="Target IP address. Default is broadcast: 255.255.255.255"
    )

    parser.add_argument("--target-port", type=int, default=5004)
    parser.add_argument("--packet-size", type=int, default=1470)
    parser.add_argument("--interval-us", type=int, default=4000)

    args = parser.parse_args()

    run_broadcast(
        target_ip=args.target_ip,
        target_port=args.target_port,
        packet_size=args.packet_size,
        interval_us=args.interval_us,
    )


if __name__ == "__main__":
    main()