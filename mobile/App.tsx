import { StatusBar } from 'expo-status-bar';
import { useCallback, useRef, useState } from 'react';
import {
  ActivityIndicator,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';

import { ApiError, FinalAnswer, streamAnswer } from './src/api.ts';
import { AnswerCard } from './src/components/AnswerCard.tsx';
import { Feedback } from './src/components/Feedback.tsx';
import { useTheme } from './src/theme.ts';

// 10.0.2.2 is the Android emulator's alias for the host machine; on a real phone, enter your computer's LAN IP.
const DEFAULT_URL =
  process.env.EXPO_PUBLIC_API_URL ?? (Platform.OS === 'android' ? 'http://10.0.2.2:8000' : 'http://localhost:8000');

const EXAMPLES = ['How do I enable CORS for localhost:3000?', 'How do I return a 201 status code?', 'What is a dependency?'];

export default function App() {
  return (
    <SafeAreaProvider>
      <Screen />
    </SafeAreaProvider>
  );
}

function Screen() {
  const t = useTheme();
  const [baseUrl, setBaseUrl] = useState(DEFAULT_URL);
  const [showServer, setShowServer] = useState(false);
  const [question, setQuestion] = useState('');
  const [text, setText] = useState('');
  const [final, setFinal] = useState<FinalAnswer | null>(null);
  const [asked, setAsked] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);

  const ask = useCallback(
    async (q: string) => {
      const trimmed = q.trim();
      if (trimmed.length < 3 || busy) return;
      abort.current?.abort();
      const ctrl = new AbortController();
      abort.current = ctrl;
      setBusy(true);
      setError(null);
      setFinal(null);
      setText('');
      setAsked(trimmed);
      try {
        await streamAnswer(
          baseUrl,
          trimmed,
          {
            onDelta: (d) => setText((prev) => prev + d),
            onDone: (a) => {
              setFinal(a);
              setText(a.text);
            },
          },
          ctrl.signal,
        );
      } catch (e) {
        if (!ctrl.signal.aborted) setError(e instanceof ApiError ? e.message : 'Something went wrong.');
      } finally {
        setBusy(false);
      }
    },
    [baseUrl, busy],
  );

  return (
    <SafeAreaView style={[styles.root, { backgroundColor: t.bg }]}>
      <StatusBar style="auto" />
      <KeyboardAvoidingView style={styles.root} behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
        <ScrollView contentContainerStyle={styles.scroll} keyboardShouldPersistTaps="handled">
          <View style={styles.header}>
            <Text style={[styles.brand, { color: t.text }]}>
              <Text style={{ color: t.brand }}>■ </Text>docops <Text style={{ color: t.muted }}>/ fastapi docs</Text>
            </Text>
            <Pressable accessibilityRole="button" onPress={() => setShowServer((s) => !s)}>
              <Text style={{ color: t.muted, fontSize: 13 }}>{showServer ? 'Hide server' : 'Server'}</Text>
            </Pressable>
          </View>

          {showServer && (
            <TextInput
              value={baseUrl}
              onChangeText={setBaseUrl}
              autoCapitalize="none"
              autoCorrect={false}
              keyboardType="url"
              style={[styles.input, { color: t.text, borderColor: t.border, backgroundColor: t.surface }]}
            />
          )}

          <Text style={[styles.title, { color: t.text }]}>Ask the FastAPI docs.</Text>
          <Text style={[styles.lede, { color: t.muted }]}>
            Cited answers, or a plain "not in the docs" when it isn't there.
          </Text>

          <View style={[styles.askRow, { borderColor: t.border, backgroundColor: t.surface }]}>
            <TextInput
              value={question}
              onChangeText={setQuestion}
              onSubmitEditing={() => ask(question)}
              placeholder="How do I…"
              placeholderTextColor={t.muted}
              returnKeyType="search"
              style={[styles.askInput, { color: t.text }]}
            />
            <Pressable
              accessibilityRole="button"
              disabled={busy}
              onPress={() => ask(question)}
              style={[styles.askBtn, { backgroundColor: t.brand, opacity: busy ? 0.6 : 1 }]}
            >
              {busy ? <ActivityIndicator color={t.onBrand} /> : <Text style={{ color: t.onBrand, fontWeight: '700' }}>Ask</Text>}
            </Pressable>
          </View>

          {!asked && (
            <View style={styles.examples}>
              {EXAMPLES.map((e) => (
                <Pressable
                  key={e}
                  onPress={() => {
                    setQuestion(e);
                    ask(e);
                  }}
                  style={[styles.chip, { borderColor: t.border, backgroundColor: t.surface }]}
                >
                  <Text style={{ color: t.text, fontSize: 14 }}>{e}</Text>
                </Pressable>
              ))}
            </View>
          )}

          {asked !== '' && <Text style={[styles.asked, { color: t.muted }]}>{asked}</Text>}
          {error && <Text style={[styles.error, { color: t.danger }]}>{error}</Text>}
          {(text !== '' || busy) && !error && (
            <AnswerCard text={text} streaming={busy && !final} refused={final?.refused} citations={final?.citations} />
          )}
          {final && <Feedback key={final.question + final.latency_s} baseUrl={baseUrl} answer={final} />}
        </ScrollView>
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1 },
  scroll: { padding: 20, gap: 14, paddingBottom: 48 },
  header: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  brand: { fontSize: 16, fontWeight: '700' },
  title: { fontSize: 30, fontWeight: '800', letterSpacing: -0.5, marginTop: 8 },
  lede: { fontSize: 15, lineHeight: 21 },
  input: { borderWidth: 1, borderRadius: 10, padding: 10, fontSize: 14 },
  askRow: { flexDirection: 'row', alignItems: 'center', borderWidth: 1, borderRadius: 14, paddingLeft: 14, padding: 6 },
  askInput: { flex: 1, fontSize: 16, paddingVertical: 8 },
  askBtn: { minWidth: 64, alignItems: 'center', justifyContent: 'center', paddingHorizontal: 16, paddingVertical: 11, borderRadius: 10 },
  examples: { gap: 8 },
  chip: { borderWidth: 1, borderRadius: 12, paddingHorizontal: 14, paddingVertical: 11 },
  asked: { fontSize: 14, fontStyle: 'italic' },
  error: { fontSize: 15, lineHeight: 21 },
});
