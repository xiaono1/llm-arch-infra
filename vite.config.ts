import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

// Using relative base './' ensures compatibility with both:
// - Project GitHub Pages: https://xiaono1.github.io/<repo-name>/
// - User/Custom domain:   https://xiaono1.github.io/
export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss()],
});
