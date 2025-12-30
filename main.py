# -*- coding: utf-8 -*-
"""
main.py
项目主程序，负责初始化、线程管理和整体流程控制。
"""
import threading
import queue
import time
import struct
import numpy as np
import os

# 导入自定义模块
from PublicHeader import NetworkConfig, SharedState, ProductConfig
from Socket_UDP import UDPSocketManager
from Inversion import ProfileModel, load_model_and_scalers, predict_profiles, calculate_stability_indices
from Dispatch import DataDispatcher, ProductPackager

# ==============================================================================
# 1. 全局配置与初始化
# ==============================================================================
CONFIG = {
    'humi_model': {
        'path': 'BP_MultiOutput_Humi.pt', 'input_size': 17, 'hidden_sizes': [20, 15], 'output_size': 37,
        'channels': {0x0189: 0, 0x0200: 1, 0x0302: 2, 0x0404: 3, 0x0508: 4, 0x0611: 5, 0x0721: 6, 0x0830: 7, 0x0950: 8,
                     0x1016: 9, 0x1110: 10, 0x1218: 11, 0x1330: 12, 0x1445: 13, 0x1570: 14}
    },
    'temp_model': {
        'path': 'BP_MultiOutput_Tem.pt', 'input_size': 19, 'hidden_sizes': [20, 15], 'output_size': 37,
        'channels': {0x0123: 0, 0x0231: 1, 0x0350: 2, 0x0451: 3, 0x0552: 4, 0x0653: 5, 0x0753: 6, 0x0853: 7, 0x0954: 8,
                     0x1054: 9, 0x1155: 10, 0x12F0: 11, 0x13F1: 12, 0x14F2: 13, 0x15F3: 14, 0x16F4: 15, 0x17F5: 16}
    },
    'common': {
        'temp_fill': 300.0, 'pressure_fill': 100000.0,
        'pressure_levels_pa': np.logspace(np.log10(100000), np.log10(1000), 37)
    }
}
MODELS = {}


# ==============================================================================
# 2. 线程目标函数
# ==============================================================================

def receiver_thread(sock_manager, raw_data_queue, shared_state):
    """
    数据接收线程 (已更新)。
    本线程现在包含一个缓冲区，用于处理粘包问题。它会从UDP套接字接收数据块
    (例如1024字节)，将它们累积到缓冲区中，然后从缓冲区提取出精确的804字节
    数据帧，再放入队列中供后续处理。
    """
    print("[Receiver] Thread started.")

    # 1. 初始化一个空的字节缓冲区，用于拼接UDP数据包
    data_buffer = b''

    # 2. 从配置中获取应用层数据帧的期望大小 (804字节)
    frame_size = ProductConfig.FRAME_SIZE

    while shared_state.run_flag:
        # 3. 从socket接收数据。由于发送端是1024字节一包，这里会收到1024字节的数据。
        #    UDPSocketManager默认的接收缓冲区大小为2048，足够容纳。
        data, _ = sock_manager.receive_data()

        if data:
            # 4. 将新收到的数据追加到缓冲区的末尾
            data_buffer += data

            # 5. 循环检查缓冲区中的数据是否足够提取一个或多个完整的数据帧
            while len(data_buffer) >= frame_size:
                # 6. 从缓冲区的开头提取一个完整的数据帧
                frame_to_process = data_buffer[:frame_size]

                # 7. 将提取出的数据帧放入原始数据队列，供处理线程使用
                raw_data_queue.put(frame_to_process)

                # 8. 从缓冲区中移除已经提取的数据帧，保留剩余部分
                data_buffer = data_buffer[frame_size:]

                # 9. 每次成功提取并放入一个数据帧后，更新遥测状态
                with shared_state.lock:
                    shared_state.telemetry.udp_receive_active = True
                    shared_state.telemetry.udp_receive_frame_count = (
                    shared_state.telemetry.udp_receive_frame_count + 1) & 0x0F
    print("[Receiver] Thread stopped.")


# 新（如果需要对尾部填充进行处理）
def processing_thread(raw_data_queue, results_queue, shared_state):
    """数据处理与反演线程"""
    print("[Processing] Thread started.")
    dispatcher = DataDispatcher()
    while shared_state.run_flag:
        try:
            raw_packet = raw_data_queue.get(timeout=1.0)
            packet = dispatcher.parse_data_packet(raw_packet)
            if packet:
                dispatcher.process_frame(packet, CONFIG['humi_model']['channels'], CONFIG['temp_model']['channels'])

            humi_dn, temp_dn, timestamps = dispatcher.get_batch()
            if humi_dn is not None:
                print(f"[Processing] Got a batch of {len(timestamps)} timestamps to process.")

                fill_values = np.array([CONFIG['common']['temp_fill'], CONFIG['common']['pressure_fill']])
                humi_input = np.hstack([humi_dn, np.tile(fill_values, (humi_dn.shape[0], 1))])
                temp_input = np.hstack([temp_dn, np.tile(fill_values, (temp_dn.shape[0], 1))])

                humi_pred = predict_profiles(MODELS['humi'], MODELS['humi_scaler_in'], MODELS['humi_scaler_out'],
                                             humi_input)
                temp_pred = predict_profiles(MODELS['temp'], MODELS['temp_scaler_in'], MODELS['temp_scaler_out'],
                                             temp_input)

                with shared_state.lock:
                    rc_params = shared_state.rc_params

                print(f"[Processing] Using parameters for stability calculation: td_1000={rc_params.param_td_1000}, "
                      f"tenv1_500={rc_params.param_tenv1_500}")

                stability = calculate_stability_indices(humi_pred, temp_pred, rc_params.param_td_1000,
                                                        rc_params.param_tenv1_500)

                humi_pred_reshaped = humi_pred.reshape(len(timestamps), 96, -1)
                temp_pred_reshaped = temp_pred.reshape(len(timestamps), 96, -1)
                stability_reshaped = stability.reshape(len(timestamps), 96, -1)

                for i, ts in enumerate(timestamps):
                    results_queue.put({
                        'timestamp': ts,
                        'humi_profile': humi_pred_reshaped[i].copy(),
                        'temp_profile': temp_pred_reshaped[i].copy(),
                        'stability_indices': stability_reshaped[i].copy()
                    })
        except queue.Empty:
            continue
    print("[Processing] Thread stopped.")

def processing_thread(raw_data_queue, results_queue, shared_state):
    """数据处理与反演线程"""
    print("[Processing] Thread started.")
    dispatcher = DataDispatcher()
    while shared_state.run_flag:
        try:
            raw_packet = raw_data_queue.get(timeout=1.0)
            packet = dispatcher.parse_data_packet(raw_packet)
            if packet:
                dispatcher.process_frame(packet, CONFIG['humi_model']['channels'], CONFIG['temp_model']['channels'])

            humi_dn, temp_dn, timestamps = dispatcher.get_batch()
            if humi_dn is not None:
                print(f"[Processing] Got a batch of {len(timestamps)} timestamps to process.")

                fill_values = np.array([CONFIG['common']['temp_fill'], CONFIG['common']['pressure_fill']])
                humi_input = np.hstack([humi_dn, np.tile(fill_values, (humi_dn.shape[0], 1))])
                temp_input = np.hstack([temp_dn, np.tile(fill_values, (temp_dn.shape[0], 1))])

                humi_pred = predict_profiles(MODELS['humi'], MODELS['humi_scaler_in'], MODELS['humi_scaler_out'],
                                             humi_input)
                temp_pred = predict_profiles(MODELS['temp'], MODELS['temp_scaler_in'], MODELS['temp_scaler_out'],
                                             temp_input)

                with shared_state.lock:
                    rc_params = shared_state.rc_params

                print(f"[Processing] Using parameters for stability calculation: td_1000={rc_params.param_td_1000}, "
                      f"tenv1_500={rc_params.param_tenv1_500}")

                stability = calculate_stability_indices(humi_pred, temp_pred, rc_params.param_td_1000,
                                                        rc_params.param_tenv1_500)

                humi_pred_reshaped = humi_pred.reshape(len(timestamps), 96, -1)
                temp_pred_reshaped = temp_pred.reshape(len(timestamps), 96, -1)
                stability_reshaped = stability.reshape(len(timestamps), 96, -1)

                for i, ts in enumerate(timestamps):
                    results_queue.put({
                        'timestamp': ts,
                        'humi_profile': humi_pred_reshaped[i].copy(),
                        'temp_profile': temp_pred_reshaped[i].copy(),
                        'stability_indices': stability_reshaped[i].copy()
                    })
        except queue.Empty:
            continue
    print("[Processing] Thread stopped.")


def sender_thread(results_queue, shared_state):
    """产品打包与发送线程 (已重构，修复文件保存和批次收集逻辑)"""
    print("[Sender] Thread started.")
    packager = ProductPackager()

    os.makedirs(ProductConfig.PACKET_OUTPUT_DIR, exist_ok=True)

    while shared_state.run_flag:
        try:
            # 1. 严格、阻塞式地收集一个完整的批次 (40帧)
            batch_results = []
            for i in range(ProductConfig.FRAMES_PER_BATCH):
                # 使用超时来允许线程在程序关闭时能够安全退出
                # 第一个item使用较长超时，后续使用较短超时，因为它们应该几乎同时到达
                timeout = 1.0 if i == 0 else 0.2
                item = results_queue.get(timeout=timeout)
                batch_results.append(item)

            # 只有当收集满40帧时，才会到达这里
            print(f"[Sender] Collected a full batch of {len(batch_results)} frames. Processing...")

            # 2. 为整个批次创建两个大的二进制数据块
            batch_profile_bytes = bytearray()
            batch_index_bytes = bytearray()

            for result in batch_results:
                with shared_state.lock:
                    prof_pkt_cnt = shared_state.profile_packet_counter
                    shared_state.profile_packet_counter += 1
                    idx_pkt_cnt = shared_state.index_packet_counter
                    shared_state.index_packet_counter += 1

                profile_packet = packager.create_profile_packet(
                    result['timestamp'], result['temp_profile'], result['humi_profile'],
                    CONFIG['common']['pressure_levels_pa'], prof_pkt_cnt
                )
                index_packet = packager.create_index_packet(
                    result['timestamp'], result['stability_indices'],
                    CONFIG['common']['pressure_levels_pa'], idx_pkt_cnt
                )

                batch_profile_bytes.extend(profile_packet)
                batch_index_bytes.extend(index_packet)

            # 3. 将两个大的数据块分别保存到一个 .dat 文件
            with shared_state.lock:
                file_idx = shared_state.output_file_index
                shared_state.output_file_index += 1

            profile_batch_filename = os.path.join(ProductConfig.PACKET_OUTPUT_DIR, f"profile_batch_{file_idx}.dat")
            index_batch_filename = os.path.join(ProductConfig.PACKET_OUTPUT_DIR, f"index_batch_{file_idx}.dat")

            with open(profile_batch_filename, 'wb') as f:
                f.write(batch_profile_bytes)
            with open(index_batch_filename, 'wb') as f:
                f.write(batch_index_bytes)

            print(
                f"[Sender] Saved batch files: {profile_batch_filename} ({len(batch_profile_bytes)} bytes) and {index_batch_filename} ({len(batch_index_bytes)} bytes)")

            # 4. 顺序发送两个大的数据块
            print("[Sender] Sending profile batch packet...")
            UDPSocketManager.send_sliced_packet(batch_profile_bytes, NetworkConfig.PROFILE_SEND_IP,
                                                NetworkConfig.PROFILE_SEND_PORT)
            print("[Sender] Sending index batch packet...")
            UDPSocketManager.send_sliced_packet(batch_index_bytes, NetworkConfig.INDEX_SEND_IP,
                                                NetworkConfig.INDEX_SEND_PORT)

            with shared_state.lock:
                shared_state.telemetry.udp_send_active = True

        except queue.Empty:
            # 如果在收集过程中超时，说明数据流可能暂时中断或程序即将关闭
            if not shared_state.run_flag:
                break  # 如果是程序关闭信号，则退出循环
            if batch_results:  # 如果收集到部分数据但超时
                print(
                    f"[Sender] Warning: Timed out while collecting a full batch. Discarding {len(batch_results)} partial frames.")
            continue
        except Exception as e:
            print(f"[Sender] Error while processing batch: {e}")

    print("[Sender] Thread stopped.")


def command_thread(sock_manager, shared_state):
    """遥控指令接收线程 (已根据新规范更新)"""
    print("[Command] Thread started.")
    while shared_state.run_flag:
        data, _ = sock_manager.receive_data()
        if data:
            try:
                # 1. 解析新的6字节包头
                header_format = '>HHH'
                if len(data) < struct.calcsize(header_format):
                    continue
                pack_id, seq, length = struct.unpack(header_format, data[:6])

                # 2. 验证包头字段
                if pack_id == 0x1780 and seq == 0xC000:
                    # 3. 提取和验证数据域
                    data_field_len = length + 1
                    expected_packet_len = 6 + data_field_len
                    if len(data) < expected_packet_len:
                        print("[Command] Received packet with incorrect length field.")
                        continue

                    data_field = data[6:expected_packet_len]

                    # 数据域格式: 功能识别(H), 指令ID(H), 板卡芯片(H), td(f), tenv(f), 校验和(H)
                    data_field_format = '>HHHffH'
                    if len(data_field) != struct.calcsize(data_field_format):
                        print("[Command] Data field length does not match expected format.")
                        continue

                    func_id, cmd_id, board_chip_id, td, tenv, checksum_recv = struct.unpack(data_field_format,
                                                                                            data_field)

                    # 4. 计算校验和
                    data_for_checksum = data_field[:-2]
                    checksum_calc = 0
                    if len(data_for_checksum) % 2 != 0: data_for_checksum += b'\x00'
                    for i in range(0, len(data_for_checksum), 2):
                        word, = struct.unpack('>H', data_for_checksum[i:i + 2])
                        checksum_calc ^= word

                    # 5. 最终验证并应用参数
                    if func_id == 0xFFFF and cmd_id == 0x0065 and board_chip_id == 0x0401 and checksum_calc == checksum_recv:
                        with shared_state.lock:
                            shared_state.rc_params.param_td_1000 = td
                            shared_state.rc_params.param_tenv1_500 = tenv
                            shared_state.telemetry.correct_command_count = (shared_state.telemetry.correct_command_count + 1) & 0x03
                        print(f"[Command] Received valid command: td_1000={td}, tenv1_500={tenv}")
                    else:
                        with shared_state.lock:
                            shared_state.telemetry.error_command_count = (shared_state.telemetry.error_command_count + 1) & 0x03
                        print(f"[Command] Received invalid command (failed data field or checksum validation).")
                else:
                    # 如果包头ID不匹配，也计为错误指令
                    with shared_state.lock:
                        shared_state.telemetry.error_command_count = (shared_state.telemetry.error_command_count + 1) & 0x03
                    print(f"[Command] Received packet with wrong header ID: {hex(pack_id)}")

            except struct.error as e:
                with shared_state.lock:
                    shared_state.telemetry.error_command_count = (shared_state.telemetry.error_command_count + 1) & 0x03
                print(f"[Command] Error parsing command packet: {e}")
    print("[Command] Thread stopped.")


def telemetry_thread(shared_state):
    print("[Telemetry] Thread started.")
    while shared_state.run_flag:
        with shared_state.lock:
            shared_state.telemetry.heartbeat_signal = not shared_state.telemetry.heartbeat_signal
            packet = shared_state.telemetry.pack()
            shared_state.telemetry.udp_receive_active = False
            shared_state.telemetry.udp_send_active = False
        UDPSocketManager.send_data_to(packet, NetworkConfig.TELEMETRY_IP, NetworkConfig.TELEMETRY_PORT)
        time.sleep(1.0)
    print("[Telemetry] Thread stopped.")


def main():
    print("======================================================")
    print("Initializing Atmospheric Profile Inversion System...")
    print("======================================================")

    try:
        cfg_h, cfg_t = CONFIG['humi_model'], CONFIG['temp_model']
        MODELS['humi'], MODELS['humi_scaler_in'], MODELS['humi_scaler_out'] = load_model_and_scalers(cfg_h['path'],
                                                                                                     ProfileModel,
                                                                                                     cfg_h[
                                                                                                         'input_size'],
                                                                                                     cfg_h[
                                                                                                         'hidden_sizes'],
                                                                                                     cfg_h[
                                                                                                         'output_size'])
        MODELS['temp'], MODELS['temp_scaler_in'], MODELS['temp_scaler_out'] = load_model_and_scalers(cfg_t['path'],
                                                                                                     ProfileModel,
                                                                                                     cfg_t[
                                                                                                         'input_size'],
                                                                                                     cfg_t[
                                                                                                         'hidden_sizes'],
                                                                                                     cfg_t[
                                                                                                         'output_size'])
        if not all(m is not None for m in MODELS.values()): raise RuntimeError("One or more models failed to load.")
    except Exception as e:
        print(f"FATAL: Model loading failed. Exiting. Error: {e}")
        return

    shared_state = SharedState()
    raw_data_queue, results_queue = queue.Queue(maxsize=4000), queue.Queue(maxsize=100)
    receiver_sock = UDPSocketManager(NetworkConfig.UDP_RECEIVE_IP, NetworkConfig.UDP_RECEIVE_PORT)
    command_sock = UDPSocketManager(NetworkConfig.COMMAND_IP, NetworkConfig.COMMAND_PORT)

    threads = [
        threading.Thread(target=receiver_thread, args=(receiver_sock, raw_data_queue, shared_state)),
        threading.Thread(target=processing_thread, args=(raw_data_queue, results_queue, shared_state)),
        threading.Thread(target=sender_thread, args=(results_queue, shared_state)),
        threading.Thread(target=command_thread, args=(command_sock, shared_state)),
        threading.Thread(target=telemetry_thread, args=(shared_state,))
    ]

    for t in threads: t.start()
    print("\nAll threads started. System is running. Press Ctrl+C to stop.")

    try:
        while True: time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutdown signal received. Stopping all threads...")
        shared_state.run_flag = False

    for t in threads: t.join()
    receiver_sock.close()
    command_sock.close()
    print("All threads and sockets closed. System shutdown complete.")


if __name__ == "__main__":
    main()

