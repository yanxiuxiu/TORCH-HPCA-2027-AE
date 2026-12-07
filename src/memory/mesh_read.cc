
#include "ns3/core-module.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
using namespace ns3;

struct Model;
struct Packet { int frame, axis, line, dst; uint32_t bytes; };
struct Link {
    Model* model; int axis, line, pos;
    uint64_t used = 0, high = 0, total = 0;
    bool busy = false;
    std::deque<Packet> queue;
    Link(Model* m, int a, int l, int p): model(m), axis(a), line(l), pos(p) {}
    bool Reserve(uint32_t bytes);
    void Receive(Packet packet);
    void TryStart();
    void Finish(uint32_t bytes);
};
struct Source {
    Model* model; int axis, line, frame = 0, dst = 0;
    uint64_t round = 0;
    bool pending = false;
    Packet packet{};
    Source(Model* m, int a, int l): model(m), axis(a), line(l) {}
    void Begin(int f, Time cold);
    void Issue();
    void Returned(Packet p);
    void Retry();
    void Advance();
};

struct Model {
    int n = 0, frames = 1, warmup = 0, axes = 1, activeLines = 1;
    uint32_t flit = 0;
    uint64_t bytesPerCore = 0, buffer = 0, sram = 0;
    double sourceGBps = 0, linkGBps = 0, sramGBps = 0;
    double hopNs = 0, coldNs = 0, computeUs = 0;
    int nextFrame = 0, consumed = 0, computingFrame = 0, finishedSources = 0;
    bool hbmBusy = false, computeBusy = false;
    uint64_t expectedPerFrame = 0, creditStalls = 0;
    std::vector<std::unique_ptr<Link>> links;
    std::vector<std::unique_ptr<Source>> sources;
    std::vector<uint64_t> received;
    std::vector<bool> arrived;
    std::vector<Time> requests, firstBlocks, hbmEnds, done, computeEnds, sramFree, coreDone;
    std::vector<uint64_t> perCoreBytes;
    Link& GetLink(int a, int l, int p) { return *links[(a*n+l)*(n-1)+p]; }
    Source& GetSource(int a, int l) { return *sources[a*n+l]; }
    Time Duration(uint64_t bytes, double GBps) { return Time::FromInteger(std::llround(bytes / GBps * 1000000), Time::FS); }
    void Initialize() {
        if (flit > buffer || flit == 0 || sourceGBps <= 0 || linkGBps <= 0 || frames <= warmup)
            throw std::runtime_error("invalid model parameter");
        if (2 * axes * bytesPerCore > sram) throw std::runtime_error("double buffers exceed SRAM");
        expectedPerFrame = uint64_t(axes)*activeLines*n*bytesPerCore;
        received.resize(frames); arrived.resize(frames);
        requests.resize(frames); firstBlocks.resize(frames); hbmEnds.resize(frames);
        done.resize(frames); computeEnds.resize(frames);
        sramFree.resize(n*n); perCoreBytes.resize(uint64_t(frames)*axes*n*n);
        coreDone.resize(uint64_t(frames)*axes*n*n);
        for (int a=0;a<axes;++a) for(int l=0;l<n;++l) {
            sources.push_back(std::make_unique<Source>(this,a,l));
            for(int p=0;p<n-1;++p) links.push_back(std::make_unique<Link>(this,a,l,p));
        }
        TryFrame();
    }
    void TryFrame() {
        if(hbmBusy || nextFrame>=frames || nextFrame-consumed>=2) return;
        int f=nextFrame++;
        hbmBusy=true; finishedSources=0; requests[f]=Simulator::Now();
        Time cold = f==0 ? PicoSeconds(std::llround(coldNs*1000)) : PicoSeconds(0);
        firstBlocks[f] = requests[f]+cold+Duration(std::min<uint64_t>(flit,bytesPerCore),sourceGBps);
        for(int a=0;a<axes;++a) for(int l=0;l<activeLines;++l) GetSource(a,l).Begin(f,cold);
    }
    void SourceDone(int f) {
        if(++finishedSources==axes*activeLines) {
            hbmEnds[f]=Simulator::Now(); hbmBusy=false;
            Simulator::ScheduleNow(&Model::TryFrame,this);
        }
    }
    void Sink(Packet p) {
        int x = p.axis==0 ? p.dst : p.line;
        int y = p.axis==0 ? p.line : p.dst;
        int core=y*n+x;
        Time start=std::max(Simulator::Now(),sramFree[core]);
        Time end=start+Duration(p.bytes,sramGBps);
        sramFree[core]=end;
        Simulator::Schedule(end-Simulator::Now(),&Model::Written,this,p);
    }
    void Written(Packet p) {
        size_t i=((p.frame*axes+p.axis)*n+p.line)*n+p.dst;
        perCoreBytes[i]+=p.bytes;
        if(perCoreBytes[i]>bytesPerCore) throw std::runtime_error("core over-delivery");
        if(perCoreBytes[i]==bytesPerCore) coreDone[i]=Simulator::Now();
        received[p.frame]+=p.bytes;
        if(received[p.frame]==expectedPerFrame) {
            done[p.frame]=Simulator::Now(); arrived[p.frame]=true;
            TryCompute();
        }
    }
    void TryCompute() {
        if(computeBusy || computingFrame>=frames || !arrived[computingFrame]) return;
        computeBusy=true;
        Simulator::Schedule(PicoSeconds(std::llround(computeUs*1e6)),&Model::ComputeDone,this,computingFrame++);
    }
    void ComputeDone(int f) {
        computeEnds[f]=Simulator::Now(); computeBusy=false; ++consumed;
        Simulator::ScheduleNow(&Model::TryFrame,this);
        TryCompute();
    }
    void Output(const std::string& path) {
        if(consumed!=frames) throw std::runtime_error("simulation ended with incomplete frames");
        for(int f=0;f<frames;++f) for(int a=0;a<axes;++a) for(int l=0;l<activeLines;++l) for(int d=0;d<n;++d)
            if(perCoreBytes[((f*axes+a)*n+l)*n+d]!=bytesPerCore) throw std::runtime_error("missing payload");
        uint64_t maximum=0; for(auto& l:links) {maximum=std::max(maximum,l->high); if(l->used!=0) throw std::runtime_error("credits leaked");}
        double period=frames==1?0:(done.back()-done[warmup]).GetSeconds()/(frames-1-warmup);
        double computePeriod=frames==1?0:(computeEnds.back()-computeEnds[warmup]).GetSeconds()/(frames-1-warmup);
        std::ofstream out(path);
        out<<std::setprecision(12)<<"{\n\"engine\":\"ns-3.47 core scheduler, custom payload mesh\",\n"
           <<"\"axes\":"<<axes<<",\"active_lines\":"<<activeLines<<",\"source_GBps\":"<<sourceGBps<<",\"flit_bytes\":"<<flit
           <<",\"output_buffer_bytes\":"<<buffer<<",\"compute_us_assumption\":"<<computeUs
           <<",\"cold_ns_assumption\":"<<coldNs<<",\"received_bytes\":"<<expectedPerFrame*frames
           <<",\"max_reserved_output_bytes\":"<<maximum<<",\"credit_stalls\":"<<creditStalls
           <<",\"steady_task_period_us\":";
        if(frames>1)out<<period*1e6;else out<<"null";
        out<<",\"steady_compute_period_us\":";
        if(frames>1)out<<computePeriod*1e6;else out<<"null";
        out<<",\"steady_payload_TBps\":";
        if(frames>1)out<<expectedPerFrame/period/1e12;else out<<"null";
        out<<",\"frames\":[\n";
        for(int f=0;f<frames;++f) {
            out<<(f?",\n":"")<<"{\"frame\":"<<f<<",\"request_us\":"<<requests[f].GetSeconds()*1e6
               <<",\"first_hbm_block_us\":"<<firstBlocks[f].GetSeconds()*1e6
               <<",\"hbm_end_us\":"<<hbmEnds[f].GetSeconds()*1e6
               <<",\"last_core_ready_us\":"<<done[f].GetSeconds()*1e6
               <<",\"request_to_last_core_us\":"<<(done[f]-requests[f]).GetSeconds()*1e6
               <<",\"first_hbm_block_to_last_core_us\":"<<(done[f]-firstBlocks[f]).GetSeconds()*1e6
               <<",\"compute_done_us\":"<<computeEnds[f].GetSeconds()*1e6<<",\"core_ready_us\":[";
            for(int a=0;a<axes;++a) for(int l=0;l<n;++l) for(int d=0;d<n;++d) {
                size_t i=((f*axes+a)*n+l)*n+d;
                out<<((a||l||d)?",":"")<<coreDone[i].GetSeconds()*1e6;
            }
            out<<"]}";
        }
        out<<"\n]}\n";
        std::cout<<path<<" completed_frames="<<frames<<"\n";
    }
};

bool Link::Reserve(uint32_t bytes) {
    if(used+bytes>model->buffer) return false;
    used+=bytes; high=std::max(high,used); return true;
}
void Link::Receive(Packet p) { queue.push_back(p); TryStart(); }
void Link::TryStart() {
    if(busy || queue.empty()) return;
    Packet p=queue.front();
    bool sink=(pos+1==p.dst);
    if(!sink && !model->GetLink(axis,line,pos+1).Reserve(p.bytes)) {++model->creditStalls;return;}
    busy=true; queue.pop_front(); total+=p.bytes;
    Time service=model->Duration(p.bytes,model->linkGBps);
    Simulator::Schedule(service,&Link::Finish,this,p.bytes);
    Time arrival=service+PicoSeconds(std::llround(model->hopNs*1000));
    if(sink) Simulator::Schedule(arrival,&Model::Sink,model,p);
    else Simulator::Schedule(arrival,&Link::Receive,&model->GetLink(axis,line,pos+1),p);
}
void Link::Finish(uint32_t bytes) {
    used-=bytes; busy=false; TryStart();
    if(pos>0) model->GetLink(axis,line,pos-1).TryStart();
    else model->GetSource(axis,line).Retry();
}
void Source::Begin(int f,Time cold) {
    frame=f; round=0; dst=model->n-1; pending=false;
    Simulator::Schedule(cold,&Source::Issue,this);
}
void Source::Issue() {
    uint32_t size=std::min<uint64_t>(model->flit,model->bytesPerCore-round*model->flit);
    Packet p{frame,axis,line,dst,size};
    Simulator::Schedule(model->Duration(size,model->sourceGBps),&Source::Returned,this,p);
}
void Source::Returned(Packet p) { packet=p; pending=true; Retry(); }
void Source::Retry() {
    if(!pending) return;
    if(packet.dst==0) model->Sink(packet);
    else {
        Link& link=model->GetLink(axis,line,0);
        if(!link.Reserve(packet.bytes)) {++model->creditStalls;return;}
        link.Receive(packet);
    }
    pending=false; Advance();
}
void Source::Advance() {
    if(--dst<0) {dst=model->n-1;++round;}
    if(round*model->flit>=model->bytesPerCore) {model->SourceDone(frame);return;}
    Issue();
}

int main(int argc,char** argv) {
    Time::SetResolution(Time::FS);
    Model model;
    std::string output="mesh_results.json";
    CommandLine cmd;
    cmd.AddValue("output","output",output);
    cmd.AddValue("axes","axes",model.axes);
    cmd.AddValue("lines","lines",model.activeLines);
    cmd.AddValue("sourceGBps","sourceGBps",model.sourceGBps);
    cmd.AddValue("flit","flit",model.flit);
    cmd.AddValue("buffer","buffer",model.buffer);
    cmd.AddValue("bytesPerCore","bytesPerCore",model.bytesPerCore);
    cmd.AddValue("sramBytes","sramBytes",model.sram);
    cmd.AddValue("sramGBps","sramGBps",model.sramGBps);
    cmd.AddValue("linkGBps","linkGBps",model.linkGBps);
    cmd.AddValue("hopNs","hopNs",model.hopNs);
    cmd.AddValue("coldNs","coldNs",model.coldNs);
    cmd.AddValue("computeUs","computeUs",model.computeUs);
    cmd.AddValue("frames","frames",model.frames);
    cmd.AddValue("warmup","warmup",model.warmup);

    cmd.AddValue("rowCores","Number of cores per row",model.n);
    cmd.Parse(argc,argv); if(model.n < 1) throw std::runtime_error("rowCores must be positive");
    if(model.axes<1 || model.axes>2) throw std::runtime_error("axes must be 1 or 2");
    if(model.activeLines<1 || model.activeLines>model.n) throw std::runtime_error("lines out of range");
    model.Initialize();
    Simulator::Run(); model.Output(output); Simulator::Destroy();
}
