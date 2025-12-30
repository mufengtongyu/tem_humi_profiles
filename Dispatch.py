# -*- coding: utf-8 -*-
"""
Dispatch.py
负责数据流的调度、解包、帧匹配和最终产品的封装。
"""
import struct
import numpy as np
from collections import OrderedDict
from PublicHeader import RecvDataPacket, ProductConfig


# ==============================================================================
# 1. 数据解包与帧匹配
# ==============================================================================
class DataDispatcher:
    def __init__(self):
        self.humi_data_pool = OrderedDict()
        self.temp_data_pool = OrderedDict()
        self.matched_timestamps = []
        self.match_counter = 0

    def parse_data_packet(self, packet_data):
        packet_format = '>5HIH H HI3h' + 'hhf' * 96 + 'HI'
        if len(packet_data) != ProductConfig.FRAME_SIZE or struct.calcsize(packet_format) != ProductConfig.FRAME_SIZE:
            print(
                f"[Dispatcher] Warning: Packet size mismatch. Expected {ProductConfig.FRAME_SIZE}, got {len(packet_data)}.")
            return None
        try:
            unpacked = struct.unpack(packet_format, packet_data)
            dn_values = [unpacked[13 + i * 3 + 2] for i in range(96)]
            return RecvDataPacket(
                channel_id=unpacked[3],
                imaging_days=unpacked[8],
                milliseconds_in_day=unpacked[9],
                dn_values=dn_values
            )
        except struct.error as e:
            print(f"[Dispatcher] Error unpacking data: {e}")
            return None

    def process_frame(self, packet: RecvDataPacket, humi_channels, temp_channels):
        timestamp = (packet.imaging_days, packet.milliseconds_in_day)

        if packet.channel_id in humi_channels:
            pool, other_pool, channel_index, num_channels = self.humi_data_pool, self.temp_data_pool, humi_channels[
                packet.channel_id], len(humi_channels)
        elif packet.channel_id in temp_channels:
            pool, other_pool, channel_index, num_channels = self.temp_data_pool, self.humi_data_pool, temp_channels[
                packet.channel_id], len(temp_channels)
        else:
            return

        if timestamp not in pool:
            pool[timestamp] = np.full((96, num_channels), np.nan)
        pool[timestamp][:, channel_index] = packet.dn_values

        if timestamp in other_pool and timestamp not in self.matched_timestamps:
            if not np.isnan(pool[timestamp]).any() and not np.isnan(other_pool[timestamp]).any():
                self.matched_timestamps.append(timestamp)
                self.match_counter += 1
                print(f"[Dispatcher] 第 {self.match_counter} 次帧匹配成功: 时间戳 {timestamp}")

    def get_batch(self):
        if len(self.matched_timestamps) >= ProductConfig.FRAMES_PER_BATCH:
            timestamps_to_process = self.matched_timestamps[:ProductConfig.FRAMES_PER_BATCH]
            self.matched_timestamps = self.matched_timestamps[ProductConfig.FRAMES_PER_BATCH:]

            humi_dn_batch = np.array([self.humi_data_pool.pop(ts) for ts in timestamps_to_process])
            temp_dn_batch = np.array([self.temp_data_pool.pop(ts) for ts in timestamps_to_process])

            humi_dn_batch = humi_dn_batch.reshape(-1, humi_dn_batch.shape[-1])
            temp_dn_batch = temp_dn_batch.reshape(-1, temp_dn_batch.shape[-1])

            return humi_dn_batch, temp_dn_batch, timestamps_to_process
        return None, None, None


# ==============================================================================
# 2. 产品封装 (已修正)
# ==============================================================================
class ProductPackager:

    @staticmethod
    def _calculate_xor_checksum(data_bytes):
        checksum = 0
        if len(data_bytes) % 2 != 0:
            data_bytes += b'\x00'
        for i in range(0, len(data_bytes), 2):
            word, = struct.unpack('>H', data_bytes[i:i + 2])
            checksum ^= word
        return checksum

    def create_profile_packet(self, timestamp, temp_pred, humi_pred, pressure_levels_pa, packet_counter):
        """
        根据精确的字节排列规范创建温湿度廓线产品包。
        """
        cfg = ProductConfig
        header = struct.pack('>HHHHHHI',
                             cfg.PROFILE_PRODUCT_ATTR, cfg.PROFILE_PRODUCT_ID, cfg.PROFILE_PAYLOAD_ID,
                             cfg.PROFILE_CHANNEL_ID, cfg.PROFILE_PERIOD, cfg.PROFILE_PACKET_LEN, packet_counter)

        sub_packet_buf = bytearray()
        sub_packet_buf.extend(struct.pack('>HHI', 0xFABC, timestamp[0], timestamp[1]))

        pressure_hpa_uint16 = (pressure_levels_pa / 100.0).astype(np.uint16)
        sub_packet_buf.extend(pressure_hpa_uint16.tobytes())

        temp_scaled = (temp_pred * 100.0).astype(np.int16)
        humi_scaled = (humi_pred * 100.0).astype(np.uint16)

        # --- 关键修正: 避免Numpy类型提升，逐个打包字节 ---
        for i in range(96):  # 遍历每个采样点
            for j in range(37):  # 遍历每个气压层
                # 按(温度, 湿度)的顺序打包
                sub_packet_buf.extend(struct.pack('>h', temp_scaled[i, j]))
                sub_packet_buf.extend(struct.pack('>H', humi_scaled[i, j]))

        data_for_checksum = header + sub_packet_buf
        checksum = self._calculate_xor_checksum(data_for_checksum)
        tail = struct.pack('>HI', checksum, cfg.END_MARKER)

        return data_for_checksum + tail

    def create_index_packet(self, timestamp, stability_indices, all_pressure_levels_pa, packet_counter):
        """
        创建大气稳定指数产品包。
        """
        cfg = ProductConfig
        header = struct.pack('>HHHHHHI',
                             cfg.INDEX_PRODUCT_ATTR, cfg.INDEX_PRODUCT_ID, cfg.INDEX_PAYLOAD_ID,
                             cfg.INDEX_CHANNEL_ID, cfg.INDEX_PERIOD, cfg.INDEX_PACKET_LEN, packet_counter)

        sub_packet_buf = bytearray()
        sub_packet_buf.extend(struct.pack('>HHI', 0xFABC, timestamp[0], timestamp[1]))

        pressure_hpa_uint16 = (all_pressure_levels_pa / 100.0).astype(np.uint16)
        sub_packet_buf.extend(pressure_hpa_uint16.tobytes())

        indices_scaled_int16 = (stability_indices.flatten() * 100.0).astype(np.int16)
        sub_packet_buf.extend(indices_scaled_int16.tobytes())

        data_for_checksum = header + sub_packet_buf
        checksum = self._calculate_xor_checksum(data_for_checksum)
        tail = struct.pack('>HI', checksum, cfg.END_MARKER)

        return data_for_checksum + tail

