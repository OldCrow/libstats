# guidedJ trace rows, mean over the rounds and both rows' sizes, per gap state, rule and wait.
# usage: awk -F, -f trace.awk trace_*.txt
FNR==1{split(FILENAME,a,"_"); w=a[4]; sub(/\.txt/,"",w); m=a[3]}
$1=="#trace" && $6 ~ /guidedJ/ {k=m" "$4" "$6" "w; n[k]++; fw[k]+=$11; wt[k]+=$16; to[k]+=$17; p9[k]+=$18; cs[k]+=$8; ru[k]+=$15; if($19>mx[k])mx[k]=$19}
END{for(k in n) printf "%-32s first=%5.1f wait=%5.1f p90=%6.1f max=%7.1f to=%.3f share=%.3f runners=%.1f\n",k,fw[k]/n[k],wt[k]/n[k],p9[k]/n[k],mx[k],to[k]/n[k],cs[k]/n[k],ru[k]/n[k]}
