# Data report

```
split  train  val  test_phone
class                        
500       73   18          10
1000      79   20          17
2000      82   20          61
5000     122   30          75
10000     93   20          64
20000     74   18          18
```

- web images after dedup: 649 (dropped 28 duplicates)
- groups: 74
- test photos: 245
- duplicates with DIFFERENT labels (fix labels!): 0
- near-duplicates across classes (check labels): 0
- web images without a row in web_sources.csv (cannot be cited!): 0
- test↔web leaks (pHash <= 4): 0
- test_meta issues: 3
  - 1 empty values in test_meta.note_id
  - 9 empty values in test_meta.side
  - 5 empty values in test_meta.series
