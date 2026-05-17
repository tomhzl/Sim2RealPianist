import mido

def listen_to_piano():
    # 1. 列出所有可用的 MIDI 输入端口
    input_names = mido.get_input_names()
    
    if not input_names:
        print("未检测到 MIDI 设备，请检查 USB 连接。")
        return

    print("可用设备列表:")
    for i, name in enumerate(input_names):
        print(f"[{i}] {name}")

    # 2. 选择设备（默认选择第一个）
    port_name = input_names[0]
    print(f"\n正在连接到: {port_name}")
    print("现在开始弹奏，按 Ctrl+C 退出...\n")

    try:
        # 3. 打开端口并循环读取消息
        with mido.open_input(port_name) as inport:
            for msg in inport:
                # 过滤掉时钟信号，只显示按键和控制器信息
                if msg.type in ['note_on', 'note_off', 'control_change']:
                    print(f"收到信号: {msg}")
                    
    except KeyboardInterrupt:
        print("\n已停止监听。")

if __name__ == "__main__":
    listen_to_piano()