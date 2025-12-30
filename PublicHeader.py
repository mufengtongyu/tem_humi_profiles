# -*- coding: utf-8 -*-
"""
PublicHeader.py
定义项目的所有常量、共享数据结构和全局配置。
"""
import threading
import struct
from collections import namedtuple


# ==============================================================================
# 1. 网络配置
# ==============================================================================
class NetworkConfig:
    UDP_RECEIVE_IP = "127.0.0.1"
    UDP_RECEIVE_PORT = 8888

    PROFILE_SEND_IP = "127.0.0.1"
    PROFILE_SEND_PORT = 18888

    INDEX_SEND_IP = "127.0.0.1"
    INDEX_SEND_PORT = 19999

    COMMAND_IP = "127.0.0.1"
    COMMAND_PORT = 8084

    TELEMETRY_IP = "127.0.0.1"
    TELEMETRY_PORT = 8085


# ==============================================================================
# 2. 产品与数据帧配置
# ==============================================================================
class ProductConfig:
    FRAME_SIZE = 804
    FRAMES_PER_BATCH = 10
    UDP_CHUNK_SIZE = 4096
    END_MARKER = 0x1B14F280

    PACKET_OUTPUT_DIR = "output_packets"

    # 温湿度廓线产品包常量
    PROFILE_PRODUCT_ATTR = 0x002A
    PROFILE_PRODUCT_ID = 0x0037
    PROFILE_PAYLOAD_ID = 0x0002
    PROFILE_CHANNEL_ID = 0x0000
    PROFILE_PERIOD = 0xFFFF
    PROFILE_PACKET_LEN = 0x37D2  # 14290 bytes (Sub-packet length)

    # 大气稳定指数产品包常量
    INDEX_PRODUCT_ATTR = 0x002A
    INDEX_PRODUCT_ID = 0x003B
    INDEX_PAYLOAD_ID = 0x0002
    INDEX_CHANNEL_ID = 0x0000
    INDEX_PERIOD = 0xFFFF
    INDEX_PACKET_LEN = 0x0352  # 850 bytes (Sub-packet length)


# ==============================================================================
# 3. 共享状态与数据结构
# ==============================================================================
RecvDataPacket = namedtuple('RecvDataPacket', ['channel_id', 'imaging_days', 'milliseconds_in_day', 'dn_values'])


class TelemetryState:
    """遥测状态结构体"""

    def __init__(self):
        self.udp_receive_active = False
        self.udp_send_active = False
        self.heartbeat_signal = False
        self.udp_receive_frame_count = 0
        self.sw_version = 1
        self.model_version = 1
        self.correct_command_count = 0
        self.error_command_count = 0

    def pack(self):
        """将遥测状态打包成4字节的二进制数据"""
        byte1 = ((1 if self.udp_receive_active else 0) << 7 |
                 (1 if self.udp_send_active else 0) << 6 |
                 (1 if self.heartbeat_signal else 0) << 5 |
                 (1 << 4) |  # 备用位
                 (self.udp_receive_frame_count & 0x0F))

        byte2 = ((self.sw_version & 0x03) << 6 |
                 (self.model_version & 0x03) << 4 |
                 (self.correct_command_count & 0x03) << 2 |
                 (self.error_command_count & 0x03))

        byte3_4 = 0xFF  # 备用16位
        return struct.pack('>BBB', byte1, byte2, byte3_4)


class RemoteControlParams:
    """遥控参数结构体"""

    def __init__(self):
        self.param_td_1000 = 237.7
        self.param_tenv1_500 = 6.5


class SharedState:
    """线程间共享的全部状态"""

    def __init__(self):
        self.lock = threading.Lock()
        self.run_flag = True
        self.telemetry = TelemetryState()
        self.rc_params = RemoteControlParams()
        self.output_file_index = 0
        self.profile_packet_counter = 0
        self.index_packet_counter = 0

