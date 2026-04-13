import socket

tcp_ip = "127.0.0.1"
tcp_port = 5005

server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_socket.bind((tcp_ip, tcp_port))
server_socket.listen(1)
print("Server is listening on", tcp_ip, tcp_port)

socket, addr = server_socket.accept()
print("Client connected from", addr)
while True:
    data = socket.recv(1024)
    if not data:
        break
    print("Received:", data.decode())