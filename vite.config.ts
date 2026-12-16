import { spawn, type ChildProcess } from 'node:child_process';
import net from 'node:net';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

const SPEECH_PORT = 8765;

function isPortOpen(port: number): Promise<boolean> {
  return new Promise((resolve) => {
    const socket = net.createConnection({ host: '127.0.0.1', port });
    socket.once('connect', () => {
      socket.destroy();
      resolve(true);
    });
    socket.once('error', () => {
      socket.destroy();
      resolve(false);
    });
  });
}

function killProcessTree(child: ChildProcess) {
  if (!child.pid || child.killed) return;
  if (process.platform === 'win32') {
    spawn('taskkill', ['/pid', String(child.pid), '/t', '/f'], {
      stdio: 'ignore',
    });
  } else {
    child.kill('SIGTERM');
  }
}

function speechBackendPlugin(): Plugin {
  let backendProcess: ChildProcess | null = null;

  const stopBackend = () => {
    if (!backendProcess) return;
    killProcessTree(backendProcess);
    backendProcess = null;
  };

  return {
    name: 'tedeskian-speech-backend',
    apply: 'serve',
    configureServer(server) {
      void isPortOpen(SPEECH_PORT).then((alreadyRunning) => {
        if (alreadyRunning) return;

        const child = spawn(
          'uv',
          ['--directory', 'backend', 'run', 'python', 'server.py'],
          {
            stdio: ['ignore', 'pipe', 'pipe'],
            windowsHide: true,
          },
        );
        backendProcess = child;

        child.stdout?.on('data', (chunk: Buffer) => {
          const line = chunk.toString().trim();
          if (line) console.log(`[speech] ${line}`);
        });

        child.stderr?.on('data', (chunk: Buffer) => {
          const line = chunk.toString().trim();
          if (line) console.log(`[speech] ${line}`);
        });

        child.once('exit', () => {
          if (backendProcess === child) backendProcess = null;
        });
      });

      server.httpServer?.once('close', stopBackend);
      process.once('exit', stopBackend);
      process.once('SIGINT', () => {
        stopBackend();
        process.exit(0);
      });
      process.once('SIGTERM', () => {
        stopBackend();
        process.exit(0);
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), speechBackendPlugin()],
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
    watch: {
      ignored: ['**/src-tauri/**', '**/backend/**'],
    },
  },
});
