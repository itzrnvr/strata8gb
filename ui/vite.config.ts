import path from 'node:path'
import { fileURLToPath } from 'node:url'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vite'

const dirname = path.dirname(fileURLToPath(import.meta.url))

// Where /v1 and /api go in dev. Default keeps the old behaviour (the proxy on the local machine);
// set STRATA_UPSTREAM to test against another host without editing this file:
//   STRATA_UPSTREAM=http://100.99.110.94:8080 npx vite --port 5177
const upstream = process.env.STRATA_UPSTREAM || 'http://127.0.0.1:8080'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      '@': path.resolve(dirname, './src'),
    },
  },
  server: {
    proxy: {
      '/v1': { target: upstream, changeOrigin: true },
      '/api': { target: upstream, changeOrigin: true },
    },
  },
})
