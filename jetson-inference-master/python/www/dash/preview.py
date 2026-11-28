#!/usr/bin/env python3

import argparse
import sys
import types
from urllib.parse import urlsplit


class PreviewResponse:
    def __init__(self, data):
        self._data = data
        self.ok = True

    def json(self):
        return self._data


class PreviewServer:
    instance = None

    def __init__(self, **kwargs):
        PreviewServer.instance = self

    @staticmethod
    def request(*args, **kwargs):
        path = urlsplit(args[-1]).path
        if path == '/resources':
            data = {'models': [], 'streams': []}
        elif path == '/status':
            data = {'alerts': [], 'running': True, 'pid': 0}
        elif path in ('/events', '/models', '/streams', '/actions'):
            data = []
        elif path == '/actions/types':
            data = {}
        else:
            data = {}
        return PreviewResponse(data)

    def start(self):
        return self

    def connect(self):
        return self


def main():
    parser = argparse.ArgumentParser(description='Run the dashboard UI with empty preview data.')
    parser.add_argument('--host', default='127.0.0.1', help='interface to bind (default: 127.0.0.1)')
    parser.add_argument('--port', default=8050, type=int, help='port to use (default: 8050)')
    args = parser.parse_args()

    server_module = types.ModuleType('server')
    server_module.Server = PreviewServer
    sys.modules['server'] = server_module

    import app

    app.app.run(host=args.host, port=args.port, debug=False, use_reloader=False)


if __name__ == '__main__':
    main()
