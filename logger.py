import sys
import os

class Logger:
    """同时将标准输出写入文件和终端"""
    def __init__(self, save_dir):
        self.terminal = sys.stdout
        self.log = open(os.path.join(save_dir, 'output.txt'), 'a', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()  # 实时写入

    def flush(self):
        self.terminal.flush()
        self.log.flush()

