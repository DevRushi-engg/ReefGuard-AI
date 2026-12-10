import type { Config } from 'tailwindcss';

const config: Config = {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        reef: {
          bg: '#F4F7FA',
          panel: '#FFFFFF',
          surfaceMuted: '#EDF2F6',
          border: '#DCE5EB',
          borderStrong: '#B8C7D3',
          sidebar: '#102D43',
          sidebarText: '#E0ECF2',
          primary: '#087F83',
          primaryInk: '#066D70',
          primaryHover: '#05585B',
          text: '#172D3B',
          secondary: '#526879',
          placeholder: '#596E7F',
          healthy: '#16734B',
          healthyBg: '#ECFDF5',
          attention: '#A65B13',
          attentionBg: '#FDF6EC',
          alert: '#AD3737',
          alertBg: '#FDF2F2',
          unknown: '#64748B',
          ring: '#066D70',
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
