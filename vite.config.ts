import { defineConfig } from 'vite';
import { resolve } from 'path';

/**
 * Vite Configuration
 * This file configures Vite for optimal development and build performance
 */
export default defineConfig({
  // Base public path
  base: './',
  
  // Build configuration
  build: {
    outDir: 'dist',
    sourcemap: true,
    rollupOptions: {
      input: {
        main: resolve(__dirname, 'index.html')
      }
    }
  },
  
  // Development server configuration
  server: {
    port: 5173,
    open: true, // Automatically open browser
    cors: true
  },
  
  // Module resolution
  resolve: {
    extensions: ['.ts', '.js', '.json']
  }
});

