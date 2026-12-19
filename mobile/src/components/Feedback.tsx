import * as Haptics from 'expo-haptics';
import { useState } from 'react';
import { ActivityIndicator, Pressable, StyleSheet, Text, TextInput, View } from 'react-native';

import { FinalAnswer, sendFeedback } from '../api.ts';
import { useTheme } from '../theme.ts';

type Props = { baseUrl: string; answer: FinalAnswer };

/** Thumbs up/down. A thumbs-down asks what was wrong, since that comment is what a reviewer needs. */
export function Feedback({ baseUrl, answer }: Props) {
  const t = useTheme();
  const [rating, setRating] = useState<'up' | 'down' | null>(null);
  const [comment, setComment] = useState('');
  const [state, setState] = useState<'idle' | 'sending' | 'sent' | 'error'>('idle');

  const submit = async (r: 'up' | 'down', note = '') => {
    setState('sending');
    try {
      await sendFeedback(baseUrl, answer, r, note);
      setState('sent');
      Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
    } catch {
      setState('error');
    }
  };

  const pick = (r: 'up' | 'down') => {
    setRating(r);
    Haptics.selectionAsync();
    if (r === 'up') submit('up');
  };

  if (state === 'sent') {
    return (
      <Text style={[styles.note, { color: t.muted }]}>
        {rating === 'up' ? 'Thanks. Logged as a good answer.' : 'Thanks. Queued for review as a new eval case.'}
      </Text>
    );
  }

  return (
    <View style={styles.wrap}>
      <View style={styles.row}>
        <Text style={[styles.label, { color: t.muted }]}>Was this right?</Text>
        {(['up', 'down'] as const).map((r) => (
          <Pressable
            key={r}
            accessibilityRole="button"
            accessibilityLabel={r === 'up' ? 'Good answer' : 'Bad answer'}
            onPress={() => pick(r)}
            style={[
              styles.btn,
              { borderColor: rating === r ? t.brand : t.border, backgroundColor: rating === r ? t.brand : t.surface },
            ]}
          >
            <Text style={{ color: rating === r ? t.onBrand : t.text, fontWeight: '600' }}>
              {r === 'up' ? 'Yes' : 'No'}
            </Text>
          </Pressable>
        ))}
        {state === 'sending' && <ActivityIndicator size="small" color={t.brand} />}
      </View>

      {rating === 'down' && (
        <View style={styles.down}>
          <TextInput
            value={comment}
            onChangeText={setComment}
            placeholder="What was wrong? (wrong page, missing detail…)"
            placeholderTextColor={t.muted}
            multiline
            style={[styles.input, { color: t.text, borderColor: t.border, backgroundColor: t.surface }]}
          />
          <Pressable
            accessibilityRole="button"
            onPress={() => submit('down', comment.trim())}
            style={[styles.send, { backgroundColor: t.brand }]}
          >
            <Text style={{ color: t.onBrand, fontWeight: '600' }}>Send</Text>
          </Pressable>
        </View>
      )}
      {state === 'error' && <Text style={[styles.note, { color: t.danger }]}>Couldn't save feedback. Try again.</Text>}
    </View>
  );
}

const styles = StyleSheet.create({
  wrap: { gap: 10, marginTop: 14 },
  row: { flexDirection: 'row', alignItems: 'center', gap: 10 },
  note: { fontSize: 13, marginTop: 14 },
  label: { fontSize: 13 },
  btn: { paddingHorizontal: 16, paddingVertical: 8, borderRadius: 999, borderWidth: 1 },
  down: { gap: 8 },
  input: { borderWidth: 1, borderRadius: 10, padding: 10, minHeight: 64, fontSize: 14, textAlignVertical: 'top' },
  send: { alignSelf: 'flex-end', paddingHorizontal: 18, paddingVertical: 9, borderRadius: 999 },
});
