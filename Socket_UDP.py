# -*- coding: utf-8 -*-
"""
Socket_UDP.py
统一管理项目中的所有UDP套接字操作。
"""
import socket
import time
from PublicHeader import ProductConfig

class UDPSocketManager:
    def __init__(self, ip, port, timeout=1.0):
        """
        初始化一个UDP套接字，用于接收或发送。
        :param ip: 绑定的IP地址
        :param port: 绑定的端口
        :param timeout: 接收超时时间
        """
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(timeout)
        try:
            self.sock.bind((ip, port))
            print(f"[Socket] Successfully bound to {ip}:{port}")
        except OSError as e:
            print(f"[Socket] FATAL: Failed to bind to {ip}:{port}. Error: {e}")
            print("[Socket] Hint: Make sure the port is not already in use.")
            raise

    def receive_data(self, buffer_size=2048):
        """接收一份UDP数据"""
        try:
            data, addr = self.sock.recvfrom(buffer_size)
            return data, addr
        except socket.timeout:
            return None, None

    def close(self):
        """关闭套接字"""
        self.sock.close()

    @staticmethod
    def send_data_to(data, ip, port):
        """
        静态方法，向指定地址发送一份数据（用于遥测等单包发送）。
        """
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.sendto(data, (ip, port))

    @staticmethod
    def send_sliced_packet(full_packet, ip, port):
        """
        静态方法，将一个大的数据包切片后发送，并增加流控。
        """
        chunk_size = ProductConfig.UDP_CHUNK_SIZE
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            try:
                # 尝试增大操作系统发送缓冲区，这有助于减少丢包
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, len(full_packet))
            except Exception as e:
                print(f"[Socket] Warning: Could not set SO_SNDBUF. {e}")

            for i in range(0, len(full_packet), chunk_size):
                sock.sendto(full_packet[i:i + chunk_size], (ip, port))
                # 关键：在发送每个数据块后短暂休眠，给网络堆栈处理时间，防止丢包
                time.sleep(0.0001) # 休眠0.1毫秒

