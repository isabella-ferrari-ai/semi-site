#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""中证半导体复盘静态站点，端口 8890。"""
import http.server
import socketserver
import os

PORT = 8890
os.chdir(os.path.dirname(os.path.abspath(__file__)))


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *a):
        pass


with socketserver.TCPServer(("127.0.0.1", PORT), Handler) as httpd:
    print(f"semi-site serving on http://127.0.0.1:{PORT}")
    httpd.serve_forever()
