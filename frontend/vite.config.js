import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Dev server proxies API calls to the FastAPI backend (`python -m src.api.app` on :8000)
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/health': 'http://localhost:8000',
      '/status': 'http://localhost:8000',
      '/metrics': 'http://localhost:8000',
      '/predict': 'http://localhost:8000',
    },
  },
  build: {
    outDir: 'dist',
  },
});
