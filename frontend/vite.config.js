import {defineConfig} from 'vite'
import tailwindcss from '@tailwindcss/vite'

const proxy = Object.fromEntries(['/auth/', '/chat', '/health', '/ready', '/metrics']
  .map(path=>[path,'http://127.0.0.1:8001']))
export default defineConfig({
  plugins: [tailwindcss()],
  server: {proxy},
  preview: {proxy}
})
