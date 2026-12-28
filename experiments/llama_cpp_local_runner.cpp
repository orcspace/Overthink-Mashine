// Opt-in local C API probe for verified llama.cpp b13747. No listener or network.
// Build against the official pinned headers and verified prebuilt CPU library.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
static std::string dehex(const std::string &h){
    if(h.size()%2)throw std::runtime_error("invalid prompt hex");
    std::string s; s.reserve(h.size()/2);
    for(size_t i=0;i<h.size();i+=2)s.push_back(char(std::stoi(h.substr(i,2),nullptr,16)));
    return s;
}
static std::vector<llama_token> ints(const std::string &s){
    std::stringstream ss(s); std::vector<llama_token> v;std::string t;
    while(std::getline(ss,t,','))v.push_back(std::stoi(t));
    return v;
}
static void json_ids(const std::vector<llama_token>&v){
    std::cout<<"[";for(size_t i=0;i<v.size();++i){if(i)std::cout<<",";std::cout<<v[i];}std::cout<<"]";
}
static void decode(llama_context *ctx,llama_batch_ext *b,const llama_token *ids,int n,int pos){
    llama_batch_ext_clear(b);
    for(int i=0;i<n;i++){
        int index=llama_batch_ext_add_token(b,0,ids[i]);
        llama_pos p=pos+i;
        if(index<0||!llama_batch_ext_set_pos(b,index,&p))throw std::runtime_error("batch rejected");
    }
    llama_batch_ext_set_output_logits(b,n-1,true);
    if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b)!=0)throw std::runtime_error("native decode failed");
    llama_synchronize(ctx);
}
static std::vector<llama_token> tokenize(const llama_vocab *v,const std::string&s){
    int n=-llama_tokenize(v,s.data(),s.size(),nullptr,0,false,true);
    if(n<=0)throw std::runtime_error("tokenize length invalid");
    std::vector<llama_token> out(n);
    if(llama_tokenize(v,s.data(),s.size(),out.data(),n,false,true)!=n)throw std::runtime_error("native tokenization failed");
    return out;
}
static int argmax(const float *p,int n){
    if(!p)throw std::runtime_error("native logits missing");
    int best=0;
    for(int i=0;i<n;i++){if(!std::isfinite(p[i]))throw std::runtime_error("nonfinite native logits");if(p[i]>p[best])best=i;}
    return best;
}
int main(int argc,char **argv){
    if(argc!=4){std::cerr<<"usage: runner MODEL BACKEND_DIR THREADS < manifest.tsv\n";return 2;}
    int threads=std::stoi(argv[3]);if(threads<1||threads>8)return 2;
    llama_model *model=nullptr; llama_context *ctx=nullptr; llama_batch_ext *batch=nullptr;
    try{
        ggml_backend_load_all_from_path(argv[2]); llama_backend_init();
        auto start=Clock::now(); auto mp=llama_model_default_params();mp.n_gpu_layers=0;
        model=llama_model_load_from_file(argv[1],mp);if(!model)throw std::runtime_error("GGUF loading failed");
        auto cp=llama_context_default_params();cp.n_ctx=1024;cp.n_batch=1024;cp.n_ubatch=512;cp.n_threads=threads;cp.n_threads_batch=threads;cp.n_seq_max=1;cp.no_perf=false;
        ctx=llama_init_from_model(model,cp);if(!ctx)throw std::runtime_error("context failed");
        batch=llama_batch_ext_init(ctx);if(!batch)throw std::runtime_error("batch failed");
        const auto *v=llama_model_get_vocab(model); int vocab=llama_vocab_n_tokens(v);
        std::cout<<std::setprecision(12)<<"{\"event\":\"load\",\"model_parameters\":"<<llama_model_n_params(model)<<",\"model_size\":"<<llama_model_size(model)<<",\"vocab_size\":"<<vocab<<",\"load_ms\":"<<ms(start)<<"}\n"<<std::flush;
        std::string line;
        while(std::getline(std::cin,line)){
            std::stringstream in(line);std::string id,mode,hex,token_text;
            if(!std::getline(in,id,'\t')||!std::getline(in,mode,'\t')||!std::getline(in,hex,'\t')||!std::getline(in,token_text))throw std::runtime_error("invalid manifest");
            if(id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::string::npos)throw std::runtime_error("invalid case id");
            auto prompt=dehex(hex);auto expected=ints(token_text);auto ids=tokenize(v,prompt);
            bool same=ids==expected;
            std::cout<<"{\"event\":\"tokenizer\",\"id\":\""<<id<<"\",\"match\":"<<(same?"true":"false")<<",\"native_tokens\":"<<ids.size()<<",\"expected_tokens\":"<<expected.size()<<"}\n"<<std::flush;
            if(!same)throw std::runtime_error("tokenizer mismatch on "+id);
            if(ids.empty()||ids.size()+48>1024)throw std::runtime_error("context bounds");
            llama_memory_clear(llama_get_memory(ctx),true);
            if(mode=="gen"){
                auto t=Clock::now();decode(ctx,batch,ids.data(),ids.size(),0);double prefill=ms(t);
                t=Clock::now();std::vector<llama_token> generated;
                for(int j=0;j<48;j++){
                    llama_token token=argmax(llama_get_logits_ith(ctx,-1),vocab);
                    generated.push_back(token);
                    if(llama_vocab_is_eog(v,token)||j==47)break;
                    decode(ctx,batch,&token,1,ids.size()+j);
                }
                std::cout<<"{\"event\":\"generation\",\"id\":\""<<id<<"\",\"prefill_ms\":"<<prefill<<",\"decode_ms\":"<<ms(t)<<",\"input_tokens\":"<<ids.size()<<",\"generated\":";
                json_ids(generated);std::cout<<"}\n"<<std::flush;
            }else if(mode=="cache"){
                if(ids.size()<2)throw std::runtime_error("cache input too short");
                int prefix=ids.size()-1;decode(ctx,batch,ids.data(),prefix,0);
                auto pmax=llama_memory_seq_pos_max(llama_get_memory(ctx),0);
                decode(ctx,batch,&ids.back(),1,prefix);
                const float *cached=llama_get_logits_ith(ctx,-1);int top_cached=argmax(cached,vocab);
                std::vector<float> copy(cached,cached+vocab);
                llama_memory_clear(llama_get_memory(ctx),true);
                decode(ctx,batch,ids.data(),ids.size(),0);
                const float *fresh=llama_get_logits_ith(ctx,-1);int top_fresh=argmax(fresh,vocab);
                double maxabs=0,sq=0,norm=0;
                for(int i=0;i<vocab;i++){double d=double(copy[i])-fresh[i];maxabs=std::max(maxabs,std::abs(d));sq+=d*d;norm+=double(fresh[i])*fresh[i];}
                std::cout<<"{\"event\":\"cache\",\"id\":\""<<id<<"\",\"prefix_tokens\":"<<prefix<<",\"prefix_pos_max\":"<<pmax<<",\"vocab_logits\":"<<vocab<<",\"max_abs\":"<<maxabs<<",\"relative_l2\":"<<std::sqrt(sq/std::max(norm,1e-30))<<",\"cached_argmax\":"<<top_cached<<",\"fresh_argmax\":"<<top_fresh<<",\"argmax_same\":"<<(top_cached==top_fresh?"true":"false")<<"}\n"<<std::flush;
            }else throw std::runtime_error("unknown mode");
        }
        llama_batch_ext_free(batch);llama_free(ctx);llama_model_free(model);llama_backend_free();return 0;
    }catch(const std::exception&e){
        std::cerr<<"local runner: "<<e.what()<<"\n";
        if(batch)llama_batch_ext_free(batch);
        if(ctx)llama_free(ctx);
        if(model)llama_model_free(model);
        llama_backend_free();return 1;
    }
}
