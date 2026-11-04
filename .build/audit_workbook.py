from pathlib import Path
import pandas as pd
import json, hashlib, re, unicodedata

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / 'data' / 'Thesis Final Dataset-EXL.xlsx'
xls = pd.ExcelFile(source)
df = pd.read_excel(source, sheet_name='gsheet')
def norm(value):
    if pd.isna(value):
        return ''
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', str(value))).strip()
ndf = df.apply(lambda column: column.map(norm))
q = ndf['Question (Bangla)']
option_columns = ['Option A', 'Option B', 'Option C', 'Option D']
correct_text = ndf.apply(lambda row: row['Option ' + row['Correct Option']] if row['Correct Option'] in 'ABCD' and len(row['Correct Option']) == 1 else None, axis=1)
groups = ndf.assign(question_group=q, correct_answer_text=correct_text).groupby('question_group')
duplicate_questions = []
for question, group in groups:
    if len(group) > 1:
        duplicate_questions.append({
            'question': question, 'count': len(group),
            'excel_rows': [int(i) + 2 for i in group.index],
            'correct_option_letters': group['Correct Option'].tolist(),
            'correct_answer_texts': group['correct_answer_text'].tolist(),
            'categories': group['Category'].tolist(),
            'different_correct_answer_text': group['correct_answer_text'].nunique() > 1,
            'identical_ordered_options': len(group[option_columns].drop_duplicates()) == 1,
        })
duplicate_options = []
for i, row in ndf.iterrows():
    options = row[option_columns].tolist()
    if len(set(options)) < 4:
        duplicate_options.append({'excel_row': int(i)+2, 'question': row['Question (Bangla)'], 'options': options, 'correct_option': row['Correct Option'], 'correct_answer_repeated': options.count(row['Option ' + row['Correct Option']]) > 1})
answer_conflicts_same_input = []
for key, group in ndf.groupby(['Question (Bangla)'] + option_columns):
    if group['Correct Option'].nunique() > 1:
        answer_conflicts_same_input.append({'excel_rows': [int(i)+2 for i in group.index], 'correct_options': group['Correct Option'].tolist()})
audit = {
    'source_path': str(source),
    'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
    'workbook_sheets': xls.sheet_names,
    'inspected_sheet': 'gsheet',
    'rows': int(len(df)), 'columns': df.columns.tolist(),
    'dtypes': {c: str(t) for c,t in df.dtypes.items()},
    'category_counts': df['Category'].value_counts().to_dict(),
    'correct_option_counts': df['Correct Option'].value_counts().to_dict(),
    'missing_values': df.isna().sum().astype(int).to_dict(),
    'empty_normalized_fields': ndf.eq('').sum().astype(int).to_dict(),
    'invalid_answer_options': sorted(set(ndf['Correct Option']) - set('ABCD')),
    'exact_duplicate_rows_after_first': int(df.duplicated().sum()),
    'normalized_duplicate_rows_after_first': int(ndf.duplicated().sum()),
    'unique_normalized_questions': int(q.nunique()),
    'repeated_normalized_question_occurrences_after_first': int(q.duplicated().sum()),
    'normalized_question_groups_with_repeats': len(duplicate_questions),
    'question_groups_with_different_correct_letters': int(groups['Correct Option'].nunique().gt(1).sum()),
    'question_groups_with_different_correct_answer_text': int(groups['correct_answer_text'].nunique().gt(1).sum()),
    'conflicting_labels_for_identical_question_and_ordered_options': len(answer_conflicts_same_input),
    'conflicting_same_input_details': answer_conflicts_same_input,
    'duplicate_question_details': duplicate_questions,
    'rows_with_duplicate_option_text': len(duplicate_options),
    'rows_with_correct_answer_text_duplicated_across_options': sum(x['correct_answer_repeated'] for x in duplicate_options),
    'duplicate_option_details': duplicate_options,
    'normalized_question_character_length': q.str.len().describe().to_dict(),
    'example_rows': df.head(3).to_dict(orient='records'),
    'requested_tac_required_columns': ['Sentence', 'Sentiment', 'Story with Violence', 'Story without Violence'],
    'requested_tac_missing_columns': [c for c in ['Sentence', 'Sentiment', 'Story with Violence', 'Story without Violence'] if c not in df],
    'task_compatibility': 'This is a Bangla commonsense multiple-choice question-answering dataset. It does not contain racism/body-shaming labels or harsh/neutral narrative columns required by the supplied TAC-Bangla specification.',
    'audit_notes': [
        'Only the user-supplied workbook was inspected. No external dataset was searched or substituted.',
        'Source workbook was not modified.',
        'Repeated questions with different answer letters do not alone establish label conflict because answer option ordering and option text may change.',
        'Semantic correctness of questions, options, explanations, and answer keys has not been established by this structural audit.',
    ],
}
out = ROOT / '.build' / 'data_audit.json'
out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({k:v for k,v in audit.items() if k not in {'duplicate_question_details', 'duplicate_option_details', 'example_rows'}}, ensure_ascii=False, indent=2))
