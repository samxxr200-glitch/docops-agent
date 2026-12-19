import { useColorScheme } from 'react-native';

const light = {
  bg: '#FAFAF7', surface: '#FFFFFF', border: '#E4E4DE', text: '#1B1F1E', muted: '#6B726F',
  brand: '#0B7A6E', onBrand: '#FFFFFF', codeBg: '#F1F1EC', danger: '#B3261E',
};
const dark: typeof light = {
  bg: '#111413', surface: '#1A1E1D', border: '#2B312F', text: '#ECEFEE', muted: '#98A19E',
  brand: '#3DBBA9', onBrand: '#06201C', codeBg: '#0C0F0E', danger: '#F2877F',
};

export type Theme = typeof light;
export const useTheme = (): Theme => (useColorScheme() === 'dark' ? dark : light);
