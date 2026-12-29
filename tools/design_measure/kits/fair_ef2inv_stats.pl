#!/usr/bin/perl
# k6fair: per mode / per rep stats of the kit ef2inv steps.jsonl copies (no python on the login node).
# design steps with confidence=0 (the 130 loop steps) vs confidence=1 (the 20 late steps with 50 sampling steps); first 2 design calls of the process dropped.
use JSON::PP; use strict;
sub med { my @a=sort{$a<=>$b}@_; return @a? ($#a%2? ($a[$#a/2-.5]+$a[$#a/2+.5])/2 : $a[$#a/2]) : "nan" }
for my $f (sort glob("$ENV{HOME}/kit-results/fair_k6/ef2inv_steps/*.jsonl")) {
  my (@lo,@hi,@all,$i); $i=0;
  open my $h,"<",$f; while(<$h>){ my $d=decode_json($_); next if ($d->{kind}//"") ne "design"; $i++; next if $i<=2; push @all,$d->{wall_s}; push @{$d->{confidence}?\@hi:\@lo},$d->{wall_s}; }
  my $s=0; $s+=$_ for @all;
  $f=~m{steps/(\w+?)_r(\d+)_job(\d+)}; printf "%s r%s job%s nlo=%d med_lo=%.4f nhi=%d med_hi=%.4f mean_all=%.4f\n",$1,$2,$3,scalar@lo,med(@lo),scalar@hi,med(@hi),@all?$s/@all:0;
}
