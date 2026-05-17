import socket
import pickle
from .midi_test import listen_to_piano

SERVER_IP = '127.0.0.1'  # 填写服务器的 IP
SERVER_PORT = 5005

client_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

try:
    print(f"[*] 正在尝试连接服务器 {SERVER_IP}...")
    client_sock.connect((SERVER_IP, SERVER_PORT))
    print("[*] 连接成功！开始同步策略...")
    while True:
        # 1. 接收来自服务器的 Action
        header = client_sock.recv(4)
        if not header: break
        size = int.from_bytes(header, 'big')
        data = client_sock.recv(size) # 这里可以加个循环接收确保稳健
        msg = pickle.loads(data)
        print(msg["action"])
except ConnectionRefusedError:
    print("[*] 服务器拒绝连接，可能未启动或已满载。")