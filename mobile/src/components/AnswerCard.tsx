import * as Linking from 'expo-linking';
import { Platform, Pressable, StyleSheet, Text, View } from 'react-native';

import { Citation } from '../api.ts';
import { shortTitle, splitCodeBlocks, stripMarkers } from '../format.ts';
import { useTheme } from '../theme.ts';

type Props = { text: string; streaming: boolean; refused?: boolean; citations?: Citation[] };

export function AnswerCard({ text, streaming, refused, citations = [] }: Props) {
  const t = useTheme();
  const segments = splitCodeBlocks(stripMarkers(text));

  return (
    <View style={[styles.card, { backgroundColor: t.surface, borderColor: refused ? t.danger : t.border }]}>
      {segments.map((s, i) =>
        s.kind === 'code' ? (
          <View key={i} style={[styles.code, { backgroundColor: t.codeBg, borderColor: t.border }]}>
            <Text selectable style={[styles.mono, { color: t.text }]}>{s.text}</Text>
          </View>
        ) : (
          <Text key={i} selectable style={[styles.body, { color: t.text }]}>{s.text}</Text>
        ),
      )}
      {streaming && <Text style={{ color: t.brand }}>▍</Text>}

      {citations.length > 0 && (
        <View style={[styles.sources, { borderTopColor: t.border }]}>
          <Text style={[styles.heading, { color: t.muted }]}>SOURCES</Text>
          {citations.map((c) => (
            <Pressable key={c.url} accessibilityRole="link" onPress={() => Linking.openURL(c.url)} style={styles.link}>
              <Text style={{ color: t.brand, fontWeight: '600', fontSize: 14 }}>{shortTitle(c.title)}</Text>
              <Text numberOfLines={1} style={{ color: t.muted, fontSize: 12 }}>{c.url.replace('https://', '')}</Text>
            </Pressable>
          ))}
        </View>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  card: { borderWidth: 1, borderRadius: 14, padding: 16, gap: 10 },
  body: { fontSize: 16, lineHeight: 24 },
  code: { borderWidth: 1, borderRadius: 10, padding: 12 },
  mono: { fontFamily: Platform.select({ ios: 'Menlo', default: 'monospace' }), fontSize: 13, lineHeight: 19 },
  sources: { borderTopWidth: StyleSheet.hairlineWidth, paddingTop: 12, gap: 8, marginTop: 4 },
  heading: { fontSize: 11, fontWeight: '700', letterSpacing: 1 },
  link: { gap: 2, paddingVertical: 2 },
});
