import { I18N } from 'astrowind:config';

export const formatter: Intl.DateTimeFormat = new Intl.DateTimeFormat(I18N?.language, {
  year: 'numeric',
  month: 'short',
  day: 'numeric',
  // 按北京时间显示日期
  timeZone: 'Asia/Shanghai',
});

export const getFormattedDate = (date: Date): string => (date ? formatter.format(date) : '');

// 北京时间下的年、月、日（月和日补零），不受构建机器所在时区影响
const ymd = new Intl.DateTimeFormat('en-CA', {
  timeZone: 'Asia/Shanghai',
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
});
export const getDateParts = (date: Date) => {
  const [year, month, day] = ymd.format(date).split('-');
  return { year: Number(year), month, day };
};

/**
 * Shortens text at a word boundary so it fits a limit (meta descriptions are
 * cut by search engines at about 155 characters). Adds an ellipsis when cut.
 */
export const truncateAtWord = (text = '', limit = 155): string => {
  if (text.length <= limit) return text;
  const cut = text.slice(0, limit - 1);
  const lastSpace = cut.lastIndexOf(' ');
  return `${(lastSpace > limit / 2 ? cut.slice(0, lastSpace) : cut).replace(/[\s,;:.]+$/, '')}…`;
};

export const trim = (str = '', ch?: string) => {
  let start = 0,
    end = str.length || 0;
  while (start < end && str[start] === ch) ++start;
  while (end > start && str[end - 1] === ch) --end;
  return start > 0 || end < str.length ? str.substring(start, end) : str;
};

