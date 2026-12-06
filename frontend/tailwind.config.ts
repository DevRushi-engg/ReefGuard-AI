import type { Config } from 'tailwindcss';

const config: Config = {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        reef: {
          bg: '#F4F7FA',
          panel: '#FFFFFF',
          border: '#DCE5EB',
          sidebar: '#102D43',
          sidebarText: '#E0ECF2',
          primary: '#087F83',
          primaryHover: '#05686D',
          text: '#172D3B',
          secondary: '#526879',
          healthy: '#16734B',
          attention: '#A65B13',
          attentionBg: '#FDF6EC',
          alert: '#AD3737',
          alertBg: '#FDF2F2',
          unknown: '#64748B',
        },
      },
      fontFamily: {
        sans: [
          'Inter',
          'system-ui',
          '-apple-system',
          'BlinkMacSystemFont',
          '"Segoe UI"',
          'Roboto',
          'sans-serif',
        ],
      },
    },
  },
  plugins: [],
};

export default config;
